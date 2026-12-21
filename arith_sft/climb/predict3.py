"""Open the readable predictor and test it on the model.

1 Which layers carry the prediction? Leave-one-out R2 from the first-answer-position activations and from the gains of one band
  of layers at a time. (Activations of the last layers almost are the answer, so the early bands are the ones that say something.)
2 Is the predictor's weight vector a way up? The linear predictor from unit gains gives every neuron and head a slope: "scale me
  up, less loss". Apply gains 1 + c * slope to the base model and to G50, against the gains the ref core really has, and
  against the predictor fitted to shuffled losses.
3 The best single units per skill, scaled in the base model and in G50.
"""
from predict2 import *
import torch
ev = Eval(tok, rows("val")); G = load_G(50); W1 = merged(W0, G); R = {}
print("\n1 leave-one-out R2 by band of layers, working cells", SKILLS)
for a, b in ((0, 4), (4, 8), (8, 12), (12, 16), (16, 20), (20, 24)):
    x = squash(first[good][:, :, a:b]).flatten(1); y = squash((gain[good][:, a * 4864:b * 4864] - 1).clamp(-10, 10))
    r = [ridge((v @ v.T).double().numpy(), Y[good])[0] for v in (x, y)]; R[f"band {a}"] = [v.tolist() for v in r]; print(f"  layers {a:2d}-{b - 1:2d}  activations {r[0].mean():+.2f} {r[0].round(2)}   gains {r[1].mean():+.2f} {r[1].round(2)}", flush=True)
def slopes(y, lam=0.1):
    X = (gain[good] - 1).clamp(-10, 10).double(); X = X - X.mean(0); KK = X @ X.T; a = torch.linalg.solve(KK + lam * KK.trace() / len(X) * torch.eye(len(X)).double(), torch.tensor(y - y.mean(0))); return -(X.T @ a).float()          # units x skills
def hookof(v):
    K = Knobs(); K.u = v[:24 * 4864].view(24, 4864).to(dev); K.z = v[24 * 4864:].view(24, NH).to(dev); return K.hook
def go(tag, W, hook=None):
    r = ev(W, hook=hook, greedy=False); R[tag] = r["nll"]; print(f"  {tag:44s} loss {sum(r['nll'].values()) / 5:.3f} | " + " ".join(f"{s} {v:.2f}" for s, v in r["nll"].items()), flush=True)
ref = (gain[names.index("ref")] - 1).clamp(-3, 3); size = ref.norm(); S = slopes(Y[good]); p = np.random.default_rng(0).permutation(len(good)); SH = slopes(Y[good][p])
print(f"\n2 per-question loss on validation. Predictor slopes at the size of the ref core's own gains; cosine of the slopes with those gains:", {s: round((S[:, i] @ ref / S[:, i].norm() / size).item(), 3) for i, s in enumerate(SKILLS)})
for nm, W in (("base", W0), ("G50", W1)):
    go(nm, W)
    if nm == "base": [go(f"base, gains of the ref core x{c}", W0, hookof(1 + c * ref)) for c in (0.25, 0.5, 1)]
    for c in (0.1, 0.25, 0.5):
        for t, v in (("mean slope", S.mean(1)), ("shuffled", SH.mean(1))): go(f"{nm}, {t} x{c}", W, hookof(1 + c * size * v / v.norm()))
    for i, s in enumerate(SKILLS): go(f"{nm}, slope of {s} x0.25", W, hookof(1 + 0.25 * size * S[:, i] / S[:, i].norm()))
print("\n3 single units found by the predictor")
def one(k, g):
    v = torch.ones(24 * 4864 + 24 * NH); l, i = map(int, k[1:].split(".")); v[l * 4864 + i if k[0] == "n" else 24 * 4864 + l * NH + i] = g; return hookof(v)
top = []
for s in ("add", "sub", "mul", "div"): top += [k for k, _ in res[f"gain/{s}"][:5]]
sg = {k: v for s in SKILLS for k, v in res[f"gain/{s}"]}
for k in dict.fromkeys(top):
    for nm, W in (("base", W0), ("G50", W1)):
        g = 2.0 if sg[k] < 0 else 0.0; go(f"{nm} {k}={g:g} (rank corr. {sg[k]:+.2f})", W, one(k, g))
json.dump(R, open(f"{OUT}/predict3.json", "w")); print("PREDICT3 DONE")
