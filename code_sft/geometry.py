"""Where do the updates of different tasks point? All inner products are taken between independent sets, so that noise does not count.
    G_ij = mean of <core_i(set a), core_j(set b)> over the independent pairs (a, b);   true cosine = G_ij / sqrt(G_ii G_jj)
Per module, summed by matrix type, by layer and in total. Then per output neuron, and by input and output subspace.
Usage: python geometry.py name name ...    (names of cores without the #set)
"""
from lib_code import *
torch.set_grad_enabled(False); names = sys.argv[1:]; C = f"{OUTD}/cores"; F = {(a, q): safe_open(f"{C}/{a}#{q}.safetensors", "pt", device=dev) for a in names for q in (0, 1)}
SC = {k: json.load(open(f"{C}/{k[0]}#{k[1]}.safetensors.json")) for k in F}; get = lambda a, q, n: F[a, q].get_tensor(n).float() * SC[a, q][n]; N = len(names)
G = torch.zeros(len(NAMES), N, N, dtype=torch.double); Ks = (8, 32, 128); sub = {(s, k): torch.zeros(N, N, dtype=torch.double) for s in ("in", "out") for k in Ks}; rnd = {(s, k): 0.0 for s, k in sub}; rows_ = {}
for m, n in enumerate(NAMES):
    X = [[get(a, q, n) for q in (0, 1)] for a in names]; R = torch.zeros(N, N, X[0][0].shape[0], device=dev)
    for i in range(N):
        for j in range(i, N):
            p = (X[i][0] * X[j][1]).sum(1) if i == j else sum((X[i][a] * X[j][b]).sum(1) for a in (0, 1) for b in (0, 1)) / 4
            R[i, j] = R[j, i] = p; G[m, i, j] = G[m, j, i] = p.double().sum().item()
    rows_[n] = R.cpu()
    for j in range(N):                                                             # top subspaces of task j, and how much of task i's shared energy lies in them
        M = X[j][0] + X[j][1]; U, _, V = torch.svd_lowrank(M, q=160, niter=4)
        for k in Ks:
            for i in range(N):
                A, B = X[i]; sub["in", k][i, j] += ((A @ V[:, :k]) * (B @ V[:, :k])).sum().item(); sub["out", k][i, j] += ((U[:, :k].T @ A) * (U[:, :k].T @ B)).sum().item()
    for k in Ks:
        w = G[m].diagonal(); rnd["in", k] = rnd["in", k] + w * k / M.shape[1]; rnd["out", k] = rnd["out", k] + w * k / M.shape[0]
cs = lambda g: g / g.diagonal().clamp(min=1e-30).sqrt()[:, None] / g.diagonal().clamp(min=1e-30).sqrt()[None]
def show(t, c): print(f"\n{t}\n{'':12s}" + "".join(f"{a[:10]:>11s}" for a in names)); [print(f"{a:12s}" + "".join(f"{v:11.3f}" for v in r)) for a, r in zip(names, c.tolist())]
T = G.sum(0); show("cosine between the ideal updates (noise removed)", cs(T)); P = torch.linalg.inv(cs(T) + 1e-6 * torch.eye(N)); show("partial cosine: what two tasks share beyond all the others", -cs(P) + 2 * torch.eye(N))
res = {"names": names, "cos": cs(T).tolist(), "size": T.diagonal().sqrt().tolist(), "partial": (-cs(P)).tolist(), "type": {}, "layer": {}, "in": {}, "out": {}}
for t in TYPES: res["type"][t] = cs(G[[i for i, n in enumerate(NAMES) if n.endswith(t)]].sum(0)).tolist()
for l in range(24): res["layer"][l] = cs(G[7 * l:7 * l + 7].sum(0)).tolist()
for (s, k), v in sub.items():
    e = v / T.diagonal()[:, None]; res[s][k] = e.tolist(); res[s][f"{k}_random"] = (rnd[s, k] / T.diagonal()).tolist()
    if k == 32: show(f"share of the row task's update inside the top {k} {s}put directions (per matrix) of the column task; random {res[s][f'{k}_random'][0]:.3f}", e)
i0 = names.index("arith")
print("\ncosine with arith, by matrix type\n" + "\n".join(f"{t:18s}" + " ".join(f"{a}:{res['type'][t][i0][j]:.2f}" for j, a in enumerate(names)) for t in TYPES))
print("\ncosine with arith, by layer\n" + "\n".join(f"{l:2d} " + " ".join(f"{a}:{res['layer'][l][i0][j]:.2f}" for j, a in enumerate(names)) for l in range(24)))
# per output neuron: is the overlap spread evenly, or carried by a few rows?
A = torch.cat([rows_[n] for n in NAMES], 2)
for a in names:
    j = names.index(a)
    if a == "arith": continue
    p = A[i0, j]; s, o = p.sort(descending=True); tot = p.sum(); c1 = (s.cumsum(0) >= 0.5 * tot).nonzero()[0].item() + 1 if tot > 0 else -1; ei, ej = A[i0, i0].clamp(min=0), A[j, j].clamp(min=0)
    res.setdefault("rows", {})[a] = dict(half_from=c1, of=len(p), frac=c1 / len(p), size_corr=float(torch.corrcoef(torch.stack([ei.sqrt(), ej.sqrt()]))[0, 1])); print(f"arith x {a:10s}: half of the inner product comes from {c1} of {len(p)} rows ({c1 / len(p):.1%}); correlation of row sizes {res['rows'][a]['size_corr']:.2f}")
json.dump(res, open(f"{OUTD}/geometry.json", "w")); torch.save({n: r.half() for n, r in rows_.items()}, f"{OUTD}/geometry_rows.pt"); print("GEOMETRY DONE")
