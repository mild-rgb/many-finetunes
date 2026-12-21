"""A predictor that can be read: predict each core's per-skill loss from what the core does to named neurons and heads.

For every core of the sweep, on the same 500 unseen training questions:
    gain   how much it scales each neuron and head: the slope of the activation in base + core on the activation in the base model
    first  what each neuron says at the first answer position: its mean activation there, per skill
Kernel ridge on these against the weight-space predictors of predict.py, leave one cell out, with and without the broken cells
(cells whose core never learned to answer at all). Then the single units whose reading follows a skill's loss best (Spearman over
cells), with the maximum over all units under 200 shuffles of the cells as the bar to clear.
"""
from knobs import *
import numpy as np
torch.set_grad_enabled(False); torch.set_float32_matmul_precision("high")
C = "/work/out/cells"; OUT = "/work/out/predict"; os.makedirs(OUT, exist_ok=True); tok = tokenizer(); W0 = load_base(); by = train_by_skill(100, 40000)
cells = {}
for l in open(f"{C}/cells.jsonl"):
    r = json.loads(l)
    if "#" not in r["cell"] and os.path.exists(f"{C}/{r['cell']}.safetensors"): cells[r["cell"]] = r
names = list(cells); N = len(names); batches = []
for s in SKILLS:
    i, k, n = encode(tok, by[s]); m = (i != PAD); m[:, 0] = False; batches.append((i.to(dev), m.to(dev), (n - 1).to(dev)))
def run(W, keep=None):
    """keep None: return base activations. Otherwise return gains against them and first-answer-position means."""
    out, first = {}, []; xy = [torch.zeros(24, 4864, device=dev), torch.zeros(24, NH, device=dev)]; xx = [torch.zeros_like(a) for a in xy]
    for b, (ids, m, n) in enumerate(batches):
        fr = torch.zeros(24, 4864, device=dev); r = torch.arange(len(ids), device=dev)
        def hook(p, l, v):
            j = {"neur": 0, "z": 1}.get(p)
            if j is not None:
                a = v[m]
                if j == 0: fr[l] = v[r, n].mean(0)
                if keep is None: out[b, j, l] = a.half().cpu()
                else:
                    u = keep[b, j, l].to(dev).float(); d = (0,) if j == 0 else (0, 2); xy[j][l] += (u * a).sum(d); xx[j][l] += (u * u).sum(d)
            return v
        forward(W, ids, hook=hook); first.append(fr)
    return out if keep is None else (torch.cat([(a / b.clamp(min=1e-6)).flatten() for a, b in zip(xy, xx)]).cpu(), torch.stack(first).cpu())
if os.path.exists(f"{OUT}/units.pt"): gain, first, names0 = torch.load(f"{OUT}/units.pt"); assert names0 == names
else:
    base = run(W0); _, fb = run(W0, base); gain, first = [], []
    for c in names: g, f = run(merged(W0, load_D(f"{C}/{c}.safetensors")), base); gain.append(g); first.append(f - fb)
    gain, first = torch.stack(gain), torch.stack(first); torch.save((gain, first, names), f"{OUT}/units.pt")
Y = np.log(np.array([[cells[c]["core"]["nll"][s] for s in SKILLS] for c in names]))
BROKEN = [c for c in names if cells[c]["core"]["acc"] < 0.5]; good = np.array([i for i, c in enumerate(names) if c not in BROKEN]); print("broken cells:", BROKEN)
K = torch.load(f"{OUT}/gram.pt"); K = K.sum(0)[:N, :N].numpy(); sz = np.sqrt(np.diag(K))
def ridge(KK, y):
    best = None; M = len(y)
    for lam in (1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1, 3):
        p = np.zeros_like(y)
        for i in range(M):
            tr = np.arange(M) != i; m = y[tr].mean(0); mu = KK[tr].mean(0); Kc = KK - mu[None] - mu[:, None] + KK[np.ix_(tr, tr)].mean()      # centre on the training cells
            p[i] = m + Kc[i, tr] @ np.linalg.solve(Kc[np.ix_(tr, tr)] + lam * np.trace(Kc[np.ix_(tr, tr)]) / M * np.eye(M - 1), y[tr] - m)
        r2 = 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
        if best is None or r2.mean() > best[0].mean(): best = (r2, lam)
    return best
def squash(x): return torch.sign(x) * torch.log1p(x.abs())
def rbf(X): D = torch.cdist(X.double(), X.double()).numpy() ** 2; return np.exp(-D / np.median(D))
gn = squash((gain - 1).clamp(-10, 10)); fa = squash(first).flatten(1); u0 = {}
KN = {"weights, linear": K, "weights, directions": K / sz[:, None] / sz, "weights, rbf": np.exp(-(sz[:, None] ** 2 + sz[None] ** 2 - 2 * K) / np.median(sz) ** 2), "unit gains, linear": (gn @ gn.T).double().numpy(), "unit gains, rbf": rbf(gn),
      "first-position activations, linear": (fa @ fa.T).double().numpy(), "first-position activations, rbf": rbf(fa)}
res = {}
for nm, idx in (("all cells", np.arange(N)), ("without the broken cells", good)):
    print(f"\nleave-one-out R2 of log loss, {nm} ({len(idx)})  {SKILLS}")
    for k, KK in KN.items(): b = ridge(KK[np.ix_(idx, idx)], Y[idx]); res[nm + "/" + k] = b[0].tolist(); print(f"  {k:36s} mean {b[0].mean():+.2f}  {b[0].round(2)}  lam {b[1]}")
def rank(x): return x.argsort(0).argsort(0).float()
def z(x): x = x - x.mean(0); return x / x.norm(dim=0).clamp(min=1e-9)
nm = lambda i: f"n{i // 4864}.{i % 4864}" if i < 24 * 4864 else f"h{(i - 24 * 4864) // NH}.{(i - 24 * 4864) % NH}"
YR = z(rank(torch.tensor(Y[good]))); g = torch.Generator().manual_seed(0)
for tag, X in (("gain", gain[good]), ("first-position activation on that skill", None)):
    print(f"\nunits whose {tag} follows the loss best over the {len(good)} working cells (Spearman; minus = more of it, less loss)")
    for i, s in enumerate(SKILLS):
        x = X if X is not None else first[good][:, i].flatten(1); R = z(rank(x)); r = YR[:, i].float() @ R; bar = np.percentile([(YR[torch.randperm(len(good), generator=g), i].float() @ R).abs().max().item() for _ in range(200)], 95)
        o = r.abs().topk(10).indices.tolist(); res[f"{tag}/{s}"] = [(nm(j), round(r[j].item(), 3)) for j in r.abs().topk(100).indices.tolist()]
        print(f"  {s:4s} bar {bar:.2f}, {int((r.abs() > bar).sum())} units above | " + "  ".join(f"{nm(j)} {r[j].item():+.2f}" for j in o))
        want = ["n22.762", "n23.3111", "n23.3639", "n19.1808", "n20.293", "n1.1711", "n0.225", "n7.2591", "n6.2095", "n5.359", "h4.13", "h14.13", "h16.6", "h16.10"]
        ix = [int(a[1:].split(".")[0]) * (4864 if a[0] == "n" else NH) + int(a.split(".")[1]) + (0 if a[0] == "n" else 24 * 4864) for a in want]; print("       known units: " + "  ".join(f"{a} {r[j].item():+.2f}" for a, j in zip(want, ix) if j < len(r)))
json.dump(dict(res=res, broken=BROKEN), open(f"{OUT}/predict2.json", "w")); print("PREDICT2 DONE")
