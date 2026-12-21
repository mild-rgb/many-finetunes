"""Do coding and arithmetic want the same named parts turned up? Gradient of each task's loss in the base model with respect to a gain on every
neuron (116,736), head output and head sharpness (336 each). Two disjoint halves of questions give a noise-free correlation, as in geometry.py.
Then a test: walk along one task's gain gradient and read the loss of the others."""
from lib_code import *
from knobs import Knobs
tok = tokenizer(); W = bf(load_base()); H = 400
P = {"arith": rows("arith_train")[-3000:], "snip": rows("snip_train")[-3000:], "words": rows("words_train")[-3000:]}; ct = rows("code_train")[-9000:]; P |= {"code_ar": [r for r in ct if REAL(r)], "code_count": [r for r in ct if not REAL(r) and not NONE(r)], "code_noar": [r for r in ct if NONE(r)]}
P["code_shuf"] = shuffled(ct); R = random.Random(8); names = list(P); g = {}
def grad(S):
    K = Knobs().req(); tot = [torch.zeros_like(p) for p in K.all()[:3]]
    for ix in S.chunks(5000):
        x, rr, cc, tg = S.batch(ix); l = F.cross_entropy((forward(W, x, hook=K.hook)[rr, cc] @ W["embed_tokens.weight"].T).float(), tg, reduction="sum") / S.n
        for t, d in zip(tot, torch.autograd.grad(l, K.all()[:3])): t -= d
    return tot
for a in names: rs = R.sample(P[a], 2 * H); g[a] = [grad(Set(tok, rs[h::2])) for h in (0, 1)]
torch.save({a: [[t.cpu() for t in h] for h in v] for a, v in g.items()}, f"{OUTD}/knob_grads.pt"); res = {}
for i, kd in enumerate(("head output", "head sharpness", "neurons")):
    X = [torch.stack([g[a][h][i].flatten() for a in names]) for h in (0, 1)]; M = X[0] @ X[1].T; M = (M + M.T) / 2; d = M.diagonal().clamp(min=1e-20).sqrt(); c = M / d[:, None] / d[None]; res[kd] = c.tolist()
    print(f"\n{kd}: cosine of the gain gradients, noise removed (reliability of one half: " + " ".join(f"{a} {(X[0][j] @ X[1][j] / X[0][j].norm() / X[1][j].norm()).item():.2f}" for j, a in enumerate(names)) + ")\n" + "\n".join(f"{a:10s}" + " ".join(f"{v:6.2f}" for v in r) for a, r in zip(names, c.tolist())))
N = {a: (g[a][0][2] + g[a][1][2]).flatten() / 2 for a in names}; top = {a: N[a].abs().topk(200).indices for a in names}; lab = lambda i: f"{i // 4864}.{i % 4864}"
print("\nshared among the 200 strongest neurons (chance 0.3)\n" + "\n".join(f"{a:10s}" + " ".join(f"{len(set(top[a].tolist()) & set(top[b].tolist())):4d}" for b in names) for a in names)); res["top200"] = {a: [lab(i) for i in top[a].tolist()] for a in names}
for a in names: print(f"{a:10s} " + " ".join(f"{lab(i)}:{N[a][i]:+.2f}" for i in top[a][:14].tolist()))
z = torch.stack([N[a] / N[a].norm() for a in names]); cm = [names.index(a) for a in ("arith", "snip", "code_ar")]; ot = [names.index(a) for a in ("words", "code_noar", "code_shuf")]
s = z[cm]; same = (s.sign().sum(0).abs() == 3); v = s.abs().min(0).values * same; ex = v - z[ot].abs().max(0).values; ix = ex.topk(15).indices; print("arithmetic wherever it occurs, not elsewhere: " + " ".join(f"{lab(i)}:" + "/".join(f"{N[names[j]][i]:+.2f}" for j in cm) for i in ix.tolist())); res["arith_only"] = [lab(i) for i in ix.tolist()]
v = z.abs().min(0).values * (z.sign().sum(0).abs() == len(names)); ix = v.topk(15).indices; print("every task: " + " ".join(f"{lab(i)}:{N['arith'][i]:+.2f}/{N['code_noar'][i]:+.2f}" for i in ix.tolist())); res["everywhere"] = [lab(i) for i in ix.tolist()]
E = {a: Set(tok, R.sample(P[a], 300)) for a in names}; b0 = {a: score(W, E[a])[1].mean().item() for a in names}; print("\nwalk along the gains of the row task (largest useful step), change of loss of the column task\n" + " " * 16 + " ".join(f"{a:>10s}" for a in names)); res["walk"] = {}
for a in names:
    u = (g[a][0][2] + g[a][1][2]) / 2; u = u / u.norm(); best = None
    for step in (1, 2, 4, 8, 16):
        K = Knobs(); K.u = 1 + step * u; l = score(W, E[a], hook=lambda p, l, x: x * K.u[l].to(x.dtype) if p == "neur" else x)[1].mean().item()
        if best is None or l < best[0]: best = (l, step)
    K.u = 1 + best[1] * u; d = {b: score(W, E[b], hook=lambda p, l, x: x * K.u[l].to(x.dtype) if p == "neur" else x)[1].mean().item() - b0[b] for b in names}; res["walk"][a] = dict(step=best[1], change=d, base=b0); print(f"{a:10s} x{best[1]:<4d} " + " ".join(f"{100 * d[b] / b0[b]:9.1f}%" for b in names), flush=True)
json.dump(res, open(f"{OUTD}/neurons.json", "w")); print("NEURONS DONE")
