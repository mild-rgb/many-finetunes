"""Train a predictor, then analyse the predictor. Loss on each skill is predicted for a left-out mixture from (a) the recipe, (b) the update
(linear in the weights), (c) neuron gains, (d) neuron activations at the first answer position. Then the predictors of coding and arithmetic are
compared: do they read the same directions, the same neurons, and does one predict the other's residual?"""
from lib_code import *
import numpy as np
from scipy.stats import spearmanr
torch.set_grad_enabled(False); C = f"{OUTD}/mixes"; R = [json.loads(l) for l in open(f"{OUTD}/mixes.jsonl")]; b = next(r for r in R if r["i"] < 0)["r"]; R = [r for r in R if r["i"] >= 0]; N = len(R)
KEYS = ["arith_val", "arith_val/neg", "snip_val", "code_val/arith", "code_val/count", "code_val/noarith", "words_val"]; Y = np.log(np.array([[r["r"][k][1] for k in KEYS] for r in R])); print(N, "mixtures; loss of the base model", {k: b[k][1] for k in KEYS})
if os.path.exists(f"{C}/gram.npy"): K = np.load(f"{C}/gram.npy")
else:
    K = np.zeros((N, N)); F = [safe_open(f"{C}/{r['i']}.safetensors", "pt", device="cpu") for r in R]; sc = [json.load(open(f"{C}/{r['i']}.safetensors.json")) for r in R]
    for n in NAMES: X = torch.stack([(f.get_tensor(n).to(dev).float() * s[n]).flatten() for f, s in zip(F, sc)]); K += (X @ X.T).double().cpu().numpy()
    np.save(f"{C}/gram.npy", K)
U = [torch.load(f"{C}/{r['i']}.pt") for r in R]; f0 = torch.load(f"{C}/base_first.pt").float(); sq = lambda x: torch.sign(x) * torch.log1p(x.abs()); first = torch.stack([sq(u[0].float() - f0).flatten() for u in U]); gain = torch.stack([sq((u[1].float() - 1).clamp(-10, 10)).flatten() for u in U]); lin = lambda X: (X @ X.T).double().numpy()
PN = list(R[0]["w"]); rec = np.array([[r["w"][k] for k in PN] + [math.log(r["steps"]) / 2, math.log(r["lr"] / 2e-4) / 2] for r in R]); rec = np.concatenate([rec, np.sqrt(np.abs(rec[:, :len(PN)]))], 1); sz = np.sqrt(np.diag(K))
KN = {"recipe": rec @ rec.T, "size of the update": np.log(sz)[:, None] @ np.log(sz)[None], "weights": K, "weights, direction only": K / sz[:, None] / sz, "neuron gains": lin(gain), "first-position activations": lin(first)}
def fit(KK, y, lam, tr):
    m = y[tr].mean(0); mu = KK[tr].mean(0); Kc = KK - mu[None] - mu[:, None] + KK[np.ix_(tr, tr)].mean(); a = np.linalg.solve(Kc[np.ix_(tr, tr)] + lam * np.trace(Kc[np.ix_(tr, tr)]) / len(tr) * np.eye(len(tr)), y[tr] - m); return m, Kc, a
def loo(KK, y, lams=(1e-3, 1e-2, .03, .1, .3, 1)):
    best = None
    for lam in lams:
        p = np.zeros_like(y)
        for i in range(N): tr = np.array([j for j in range(N) if j != i]); m, Kc, a = fit(KK, y, lam, tr); p[i] = m + Kc[i, tr] @ a
        r2 = 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
        if best is None or r2.mean() > best[0].mean(): best = (r2, lam, p)
    return best
res = {}; print("\nR2 of the left-out mixture".ljust(31) + " ".join(f"{k.replace('_val', ''):>13s}" for k in KEYS)); sh = np.random.default_rng(0)
for k, KK in KN.items(): r2, lam, p = loo(KK, Y); res[k] = dict(r2=r2.tolist(), lam=lam); print(f"{k:30s}" + " ".join(f"{v:13.2f}" for v in r2), f" lam {lam}")
print("shuffled losses, weights      ", " ".join(f"{v:13.2f}" for v in np.mean([loo(K, Y[sh.permutation(N)])[0] for _ in range(5)], 0)))
al = np.arange(N); print("\ncosine between the linear predictors of two skills (what lowers loss)")
for nm, KK in (("weights", K), ("neuron gains", KN["neuron gains"]), ("first-position activations", KN["first-position activations"])):
    _, Kc, a = fit(KK, Y, res[nm]["lam"], al); g = a.T @ Kc @ a; c = g / np.sqrt(np.diag(g))[:, None] / np.sqrt(np.diag(g)); res[nm]["cos"] = c.tolist(); print(nm); print("\n".join(f"  {k:18s}" + " ".join(f"{v:6.2f}" for v in r) for k, r in zip(KEYS, c)))
print("\ncorrelation of the losses themselves over mixtures"); cY = np.corrcoef(Y.T); print("\n".join(f"  {k:18s}" + " ".join(f"{v:6.2f}" for v in r) for k, r in zip(KEYS, cY))); res["loss_corr"] = cY.tolist()
X = np.array([[r["w"][k] * r["steps"] / 40 for k in PN] for r in R]); Xc, Yc = X - X.mean(0), Y - Y.mean(0); B = np.linalg.solve(Xc.T @ Xc + .3 * np.eye(len(PN)), Xc.T @ Yc); e = Yc - Xc @ B; se = np.sqrt((e ** 2).sum(0) / (N - len(PN) - 1) * np.diag(np.linalg.inv(Xc.T @ Xc + .3 * np.eye(len(PN))))[:, None])
print("\neffect of 40 steps of one kind of data (rows) on log loss (columns), linear fit (* = beyond 3 standard errors)\n" + " " * 12 + " ".join(f"{k.replace('_val', ''):>13s}" for k in KEYS) + "\n" + "\n".join(f"{k:12s}" + " ".join(f"{v:12.2f}{'*' if abs(v) > 3 * s else ' '}" for v, s in zip(r, q)) for k, r, q in zip(PN, B, se))); res["data_effect"] = dict(rows=PN, cols=KEYS, B=B.tolist(), se=se.tolist())
# single neurons: whose first-position activation follows the loss, and is it the same neuron for both skills?
F1 = torch.stack([(u[0].float() - f0) for u in U]).numpy(); pi = {k: i for i, k in enumerate(probe)} if (probe := PN) else {}
rk = lambda x: np.argsort(np.argsort(x, 0), 0).astype(np.float32)
def corr(x, y): x, y = rk(x), rk(y); x -= x.mean(0); y -= y.mean(0); return (x * y[:, None]).sum(0) / np.sqrt((x ** 2).sum(0) * (y ** 2).sum() + 1e-9)
sel = {"arith_val": ["add", "sub", "neg", "mul", "div"], "code_val/arith": ["code_ar"], "code_val/noarith": ["code_noar"], "words_val": ["words"]}; cc = {}
for k, ps in sel.items(): x = F1[:, [pi[p] for p in ps]].mean(1).reshape(N, -1); cc[k] = corr(x, Y[:, KEYS.index(k)]); null = np.quantile([np.abs(corr(x[:, ::7], sh.permutation(Y[:, KEYS.index(k)]))).max() for _ in range(40)], .95); o = np.argsort(-np.abs(cc[k])); print(f"{k:18s} bar {null:.2f}, neurons over it {(np.abs(cc[k]) > null).sum()}, top " + " ".join(f"{i // 4864}.{i % 4864}:{cc[k][i]:+.2f}" for i in o[:12])); res.setdefault("units", {})[k] = [f"{i // 4864}.{i % 4864}" for i in o[:200]]
ks = list(sel); print("correlation over all neurons of (how well it tracks skill a, skill b)"); [print(f"  {a:18s}" + " ".join(f"{np.corrcoef(cc[a], cc[b_])[0, 1]:6.2f}" for b_ in ks)) for a in ks]; print("shared among the top 200: " + " ".join(f"{a}&{b_}:{len(set(res['units'][a]) & set(res['units'][b_]))}" for i, a in enumerate(ks) for b_ in ks[i + 1:]))
json.dump(res, open(f"{OUTD}/predictor.json", "w")); print("PREDICTOR DONE")
