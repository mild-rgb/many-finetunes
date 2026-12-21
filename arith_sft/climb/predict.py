"""Train predictors of arithmetic skill on the core updates of the sweep, then open them and test what they point at.

1 Path gradients. For every skill s, g_s = mean over t in (0, 1) of -dL_s/dW at base + t G50 (dense, unseen training questions).
  By the fundamental theorem <g_s, G50> is the loss that G50 removes, so it can be split over modules exactly.
2 Predictors of a core's per-skill loss (log scale), scored on held-out cells (leave one out):
    size       log |core|                         cosG50   cosine with G50
    kernel     ridge on the raw core matrices (Gram matrix), i.e. a linear map from weights to skill
    path       <g_s, core> for the 5 skills       path+    the same split into early / middle / late layers, attention / MLP
3 Opening the kernel predictor: its weight matrix w_s = sum_i a_i core_i is a direction in weight space, "more of this, more
  skill". Compared with g_s and G50, then tested by adding it to the base model and to G50.
"""
import sys, glob
from knobs import *
from safetensors import safe_open
torch.set_float32_matmul_precision("high")
OUT = "/work/out/predict"; os.makedirs(OUT, exist_ok=True); C = "/work/out/cells"; R = {}
def say(*a): print(*a, flush=True)
tok = tokenizer(); W0 = load_base(); G = load_G(50); ev = Eval(tok, rows("val"))
cells = {}
for l in open(f"{C}/cells.jsonl"):
    r = json.loads(l)
    if os.path.exists(f"{C}/{r['cell']}.safetensors"): cells[r["cell"]] = r
names = list(cells); N = len(names); say(N, "cells")
# ---------------- 1 path gradients
if os.path.exists(f"{OUT}/pathgrad.pt"): PG = torch.load(f"{OUT}/pathgrad.pt")
else:
    by = train_by_skill(256); PG = {s: {n: torch.zeros_like(G[n], device="cpu") for n in NAMES} for s in SKILLS}; chk = {}
    TS = [0.03, 0.12, 0.25, 0.4, 0.6, 0.85]; WT = [0.075, 0.11, 0.14, 0.175, 0.225, 0.275]                # denser where the loss falls fast
    for s in SKILLS:
        ids, kind, _ = encode(tok, by[s]); ids, kind = ids.to(dev), kind.to(dev)
        with torch.no_grad(): chk[s] = [answer_loss(merged(W0, G, t), ids, kind, None).item() for t in (0, 1)]
        for t, wt in zip(TS, WT):
            W = merged(W0, G, t); P = [W[n + ".weight"].requires_grad_(True) for n in NAMES]; acc = [torch.zeros_like(p) for p in P]
            for a in range(0, 256, 32):
                for x, y in zip(acc, torch.autograd.grad(answer_loss(W, ids[a:a + 32], kind[a:a + 32], None), P)): x -= y / 8
            for n, x in zip(NAMES, acc): PG[s][n] += wt * x.cpu()
            del W, P, acc
        pred = sum((PG[s][n].to(dev) * G[n]).sum().item() for n in NAMES); say(f"{s}: loss {chk[s][0]:.3f} -> {chk[s][1]:.3f}, drop {chk[s][0] - chk[s][1]:.3f}, path integral {pred:.3f}")
    torch.save(PG, f"{OUT}/pathgrad.pt")
# ---------------- Gram matrices per module: cores, G50, path gradients, row-normalised path gradients
if os.path.exists(f"{OUT}/gram.pt"): K = torch.load(f"{OUT}/gram.pt")
else:
    fs = {c: safe_open(f"{C}/{c}.safetensors", "pt") for c in names}; sc = {c: json.load(open(f"{C}/{c}.safetensors.json")) for c in names}; K = torch.zeros(168, N + 11, N + 11, dtype=torch.float64)
    for j, n in enumerate(NAMES):
        X = [fs[c].get_tensor(n).to(dev).float() * sc[c][n] for c in names] + [G[n]] + [PG[s][n].to(dev) for s in SKILLS]
        X += [x / x.norm(dim=1, keepdim=True).clamp(min=1e-20) / math.sqrt(DIN[n]) for x in X[-5:]]
        X = torch.stack([x.flatten() for x in X]); K[j] = (X @ X.T).double().cpu(); del X
    torch.save(K, f"{OUT}/gram.pt")
KT = K.sum(0); d = KT.diagonal().sqrt(); cosm = KT / d[:, None] / d[None]; iG, iP, iR = N, N + 1, N + 6
say("\ncosine between the skills' path gradients (raw)      ", SKILLS); say(cosm[iP:iP + 5, iP:iP + 5].numpy().round(3))
say("cosine between the skills' path gradients (row-normalised)"); say(cosm[iR:iR + 5, iR:iR + 5].numpy().round(3))
say("cosine of G50 with raw path gradients", cosm[iG, iP:iP + 5].numpy().round(3), " row-normalised", cosm[iG, iR:iR + 5].numpy().round(3))
say("\nwhich module types and layers carry G50's loss drop, per skill (share, %)")
drop = K[:, iG, iP:iP + 5]; tot = drop.sum(0)
for t in range(7): say(f"  {TYPES[t]:20s}", (100 * drop[t::7].sum(0) / tot).numpy().round(1))
for a in range(0, 24, 4): say(f"  layers {a:2d}-{a + 3:2d}       ", (100 * drop[a * 7:(a + 4) * 7].sum(0) / tot).numpy().round(1))
# ---------------- 2 predictors
import numpy as np
Y = np.log(np.array([[cells[c]["core"]["nll"][s] for s in SKILLS] for c in names])); base = ev(W0, greedy=False)["nll"]; Y0 = np.log([base[s] for s in SKILLS])
Kc = KT[:N, :N].numpy(); size = np.sqrt(np.diag(Kc)); F1 = {"size": np.log(size)[:, None], "cosG50": cosm[:N, iG].numpy()[:, None], "size+cosG50": np.stack([np.log(size), cosm[:N, iG].numpy()], 1)}
f = KT[:N, iP:iP + 5].numpy(); F1["path"] = f; gr = [[j for j in range(168) if a <= j // 7 < a + 8 and (j % 7 < 4) == att] for a in (0, 8, 16) for att in (True, False)]
Fp = np.stack([K[g].sum(0)[:N, iP:iP + 5].numpy() for g in gr], 1); F1["path+"] = Fp.reshape(N, -1)
def ridge_loo(KK, y, lams):
    best = None
    for lam in lams:
        p = np.zeros_like(y)
        for i in range(len(y)):
            tr = [j for j in range(len(y)) if j != i]; m = y[tr].mean(0); a = np.linalg.solve(KK[np.ix_(tr, tr)] + lam * np.trace(KK) / len(y) * np.eye(len(tr)), y[tr] - m); p[i] = m + KK[i, tr] @ a
        r2 = 1 - ((y - p) ** 2).sum(0) / ((y - y.mean(0)) ** 2).sum(0)
        if best is None or r2.mean() > best[0].mean(): best = (r2, lam, p)
    return best
lams = [1e-4, 1e-3, 1e-2, 0.03, 0.1, 0.3, 1, 3]; H = np.eye(N) - 1 / N; say(f"\nleave-one-out R2 of log loss per skill {SKILLS}")
def kern(X): X = (X - X.mean(0)) / (X.std(0) + 1e-12); return X @ X.T
def rbf(X): X = (X - X.mean(0)) / (X.std(0) + 1e-12); D = ((X[:, None] - X[None]) ** 2).sum(-1); return np.exp(-D / np.median(D))
KN = {**{k: kern(v) for k, v in F1.items()}, "path rbf": rbf(np.sign(f) * np.log1p(np.abs(f))), "kernel (weights)": Kc, "kernel (directions)": Kc / size[:, None] / size[None], "kernel rbf (weights)": np.exp(-(size[:, None] ** 2 + size[None] ** 2 - 2 * Kc) / np.median(size) ** 2)}
for k, KK in KN.items(): b = ridge_loo(KK, Y, lams); say(f"  {k:22s} mean {b[0].mean():+.2f}  {b[0].round(2)}  lam {b[1]}"); R[k] = b[0].tolist()
# ---------------- 3 open the kernel predictor
b = ridge_loo(Kc, Y, lams); al = np.linalg.solve(Kc + b[1] * np.trace(Kc) / N * np.eye(N), Y - Y.mean(0)); al = -al                  # minus: towards LOWER loss
def combo(a):
    S = {n: torch.zeros_like(G[n]) for n in NAMES}
    for c, w in zip(names, a):
        if abs(w) < 1e-9: continue
        D = load_D(f"{C}/{c}.safetensors")
        for n in NAMES: S[n] += w * D[n]
    return S
ext = np.zeros((N + 11, 5)); ext[:N] = al; q = KT.numpy(); nw = np.sqrt(np.einsum("is,ij,js->s", ext, q, ext)); say("\nweight matrix of the kernel predictor, cosine with: path gradients of each skill (raw | row-normalised) | G50")
for i, s in enumerate(SKILLS): v = ext[:, i] @ q / nw[i] / d.numpy(); say(f"  w_{s:4s}", v[iP:iP + 5].round(3), "|", v[iR:iR + 5].round(3), "|", v[iG].round(3), " top cells:", " ".join(f"{names[j]}{al[j, i] * size[j]:+.2f}" for j in np.argsort(-np.abs(al[:, i] * size))[:6]))
gs = d[iG].item(); al_all = (al / nw).mean(1); al_all /= math.sqrt(al_all @ Kc @ al_all); w_all = combo(al_all * gs); res = []
def test(tag, D): r = ev(merged(W0, D)); res.append((tag, r)); say(f"  {tag:34s} acc {r['acc']:.4f} " + " ".join(f"{s} {r['by'][s][0]:.3f}/{r['nll'][s]:.2f}" for s in SKILLS))
say("\npatch tests (w_all = mean of the five weight matrices, at the size of G50)"); add = lambda a, x, b, y: {n: a * x[n] + b * y[n] for n in NAMES}
test("G50", G)
for c in (0.5, 1.0): test(f"base + {c} w_all", {n: c * w_all[n] for n in NAMES})
for c in (0.15, 0.3, 0.5): test(f"G50 + {c} w_all", add(1, G, c, w_all))
perm = np.random.default_rng(0).permutation(N); wr = al_all[perm]; wr = wr / math.sqrt(wr @ Kc @ wr); w_r = combo(wr * gs); test("base + 1 shuffled predictor", w_r); test("G50 + 0.3 shuffled predictor", add(1, G, 0.3, w_r))
for i, s in enumerate(SKILLS):
    D = combo(al[:, i] / nw[i] * gs); test(f"G50 + 0.3 w_{s}", add(1, G, 0.3, D)); del D
for s in ("mul", "div"):                                                                  # the raw and row-normalised path gradient itself as a direction
    X = {n: PG[s][n].to(dev) for n in NAMES}; X = {n: X[n] / X[n].norm(dim=1, keepdim=True).clamp(min=1e-20) / math.sqrt(DIN[n]) for n in NAMES}; c = gs / math.sqrt(dot(X, X)); test(f"G50 + 0.2 row-normalised g_{s}", add(1, G, 0.2 * c, X))
json.dump(dict(r2=R, tests=res, names=names, alpha=al.tolist(), cos=cosm.tolist(), drop=drop.tolist()), open(f"{OUT}/predict.json", "w")); say("PREDICT DONE")
