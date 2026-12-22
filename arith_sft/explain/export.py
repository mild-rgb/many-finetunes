"""From small.pt to the files of the page: readers, 8-bit weights, checks. Usage: python export.py DIR   (DIR/small.pt -> DIR/model.bin, DIR/model.json)"""
from smallnet import *
D_ = sys.argv[1]; S = torch.load(f"{D_}/small.pt", map_location=dev, weights_only=False); VOC, R = S["VOC"], S["R"]; VT = torch.tensor(VOC, device=dev); LUT = torch.zeros(E.shape[0], dtype=torch.long, device=dev); LUT[VT] = torch.arange(len(VOC), device=dev)
BIG = [k for k in S["P"] if k[0] in "qkvogud" and k[1:].isdigit()]                           # stored as 8-bit rows with one scale each
def q8(w): s = w.abs().amax(1).clamp(min=1e-9) / 127; return (w / s[:, None]).round().clamp(-127, 127), s
P = {k: ((lambda q: q[0] * q[1][:, None])(q8(v)) if k in BIG else v) for k, v in S["P"].items()}; NET = dict(P=P, pk=S["pk"], pv=S["pv"], LUT=LUT); ans = lambda I, K, p: VT[small(NET, I, K)[torch.arange(len(I)), p - NP].argmax(-1)]; full = lambda I, K, p: (run(I)[torch.arange(len(I)), p] @ E.T).argmax(-1)
g = random.Random(77); Q = [question(g) for _ in range(24000)]; A = decode(Q, ans); log("answered")
def fitlog(X, y, k, l2=1e-3, steps=150):
    """multinomial logistic regression; returns weights on the raw state, and held-out accuracy (last fifth)"""
    n = len(X) * 4 // 5; m, s = X[:n].mean(0), X[:n].std(0).mean() + 1e-9
    with torch.enable_grad():
        B = torch.zeros(k, X.shape[1] + 1, device=dev, requires_grad=True); o = torch.optim.LBFGS([B], max_iter=steps, history_size=20, line_search_fn="strong_wolfe"); Z = torch.cat([(X - m) / s, torch.ones(len(X), 1, device=dev)], 1)
        def f(): o.zero_grad(); L = F.cross_entropy(Z[:n] @ B.T, y[:n]) + l2 * B[:, :-1].pow(2).sum(); L.backward(); return L
        o.step(f)
    B = B.detach(); acc = ((Z[n:] @ B.T).argmax(1) == y[n:]).float().mean().item(); W_ = B[:, :-1] / s; return torch.cat([W_, (B[:, -1] - W_ @ m)[:, None]], 1), acc
Zd, Zb, y, ops, yb, yo = [], [], [], [], [], []                                             # state at the positions that write a digit; at the last digit of b
for s in range(0, len(Q), 600):
    I, K, n = pad([build(q, a) for q, a in zip(Q[s:s + 600], A[s:s + 600])]); L, Z, _ = small(NET, I, K, True); T = L[..., LUT[DG]].argmax(-1); full_top = VT[L.argmax(-1)]; m = (K[:, NP:] >= 10) & torch.isin(full_top, DG); Z = torch.stack(Z, 2); Zd.append(Z[m][:, 10:]); y.append(T[m])
    op = torch.tensor([q[1] == "-" for q in Q[s:s + 600]], device=dev); ops.append(op[:, None].expand_as(m)[m]); lb = torch.tensor([len(str(q[0])) + len(str(q[2])) for q in Q[s:s + 600]], device=dev); Zb.append(Z[torch.arange(len(op)), lb]); yo.append(op); yb.append(torch.tensor([(q[2] > q[0]) - (q[2] < q[0]) for q in Q[s:s + 600]], device=dev))
Zd, Zb, y, ops, yb, yo = (torch.cat(x) for x in (Zd, Zb, y, ops, yb, yo)); log("states", len(y)); RD = {}
for o, nm in ((0, "+"), (1, "-")):
    X = Zd[ops == bool(o)]; t = y[ops == bool(o)]; pr = torch.randperm(len(t), generator=torch.Generator().manual_seed(0)).to(dev)[:40000]; X, t = X[pr], t[pr]; H, Cl, ac, er = [], [], [], []
    for l in range(14): B, a = fitlog(X[:, l], t, 10); H.append(B); ac.append(a)
    ang = 2 * math.pi * t.float(); Y = torch.stack([(ang / 10).cos(), (ang / 10).sin(), (ang / 5).cos(), (ang / 5).sin(), (ang / 2).cos()], 1); n = len(t) * 4 // 5
    for l in range(14): Z = torch.cat([X[:, l], torch.ones(len(X), 1, device=dev)], 1); G = Z[:n].T @ Z[:n]; B = torch.linalg.solve(G + 1e-4 * G.diagonal().mean() * torch.eye(R + 1, device=dev), Z[:n].T @ Y[:n]).T; Cl.append(B); er.append([1 - ((Z[n:] @ B.T - Y[n:])[:, i].pow(2).sum() / (Y[n:][:, i] - Y[n:][:, i].mean(0)).pow(2).sum()).item() for i in ([0, 1], [2, 3], [4])])
    log(f"digit reader, {nm}, held out, after layers 10..23: " + p2(ac)); log("   clock hands, explained variance period 10 | 5 | 2 after layers 10..23: " + " | ".join(p2(e[i] for e in er) for i in range(3)))
    M = torch.stack([X[t == v][:, 11].mean(0) for v in range(10)]); mu = M.mean(0); RD[nm] = dict(digit=torch.stack(H), clock=torch.stack(Cl), mu=mu, M=M - mu, inv=torch.linalg.pinv(M - mu))
bo, bl = [], []; a1, a2 = [], []; k = yb != 0
for l in range(24): B, a = fitlog(Zb[:, l], yo.long(), 2); bo.append(B[1] - B[0]); a1.append(a); B, a = fitlog(Zb[k][:, l], (yb[k] > 0).long(), 2); bl.append(B[1] - B[0]); a2.append(a)
log("notice board, last digit of b: operator after layers 0..23 " + p2(a1)); log("   second number larger " + p2(a2))
# ---------------------------------------------------------------- checks of the rounded copy against the full model
g = random.Random(123); T_ = [question(g) for _ in range(4000)]; fa, sa = decode(T_, full), decode(T_, ans); same = np.array([txt(a) == txt(b) for a, b in zip(fa, sa)]); acc = lambda O, f=lambda q: True: np.mean([txt(a) == str(true(q)) for a, q in zip(O, T_) if f(q)]); chk = {"n": len(T_), "same": float(same.mean()), "acc_full": float(acc(fa)), "acc_small": float(acc(sa))}
for nm, f in (("+", lambda q: q[1] == "+"), ("- positive", lambda q: q[1] == "-" and true(q) >= 0), ("- negative, space", lambda q: true(q) < 0 and q[3]), ("- negative, no space", lambda q: true(q) < 0 and not q[3]), ("up to 2 digits", lambda q: max(q[0], q[2]) < 100), ("3-4 digits", lambda q: 99 < max(q[0], q[2]) < 10000), ("5 digits", lambda q: max(q[0], q[2]) > 9999)): i = [f(q) for q in T_]; log(f"  {nm}: n {sum(i)} same answer {same[i].mean():.3f}; right: full {acc(fa, f):.3f} small {acc(sa, f):.3f}"); chk[nm] = float(same[i].mean())
g = random.Random(0); SEEN = {question(g)[:3] for _ in range(140000)}; new = np.array([q[:3] not in SEEN for q in T_]); chk["new"], chk["same_new"] = int(new.sum()), float(same[new].mean())      # questions that were not in the fitting data (most short ones were)
log("rounded copy, all:", chk); dp, da, cs = [], [], []
for s in range(0, 2000, 250):
    I, K, n = pad([build(q, a) for q, a in zip(T_[s:s + 250], fa[s:s + 250])]); X, At = [], []; h = run(I, resid=lambda l, x: X.append(x[:, NP:] @ S["U"]), att=lambda l, a: At.append(a[:, :, NP:].clone())); L, Z, As = small(NET, I, K, True); m = K[:, NP:] >= 0; a = m & (K[:, NP:] >= 10); pf, ps = (h[:, NP:] @ E[VT].T).softmax(-1)[a], L.softmax(-1)[a]; dp.append((pf - ps).abs().sum(-1) / 2); da.append(torch.stack([(p - q).abs().sum(-1).transpose(1, 2)[a].mean(0) / 2 for p, q in zip(At, As)])); cs.append(torch.stack([F.cosine_similarity(x[m], z[m], dim=-1).mean() for x, z in zip(X, Z)]))
da = torch.stack(da).mean(0); chk["prob_diff"] = torch.cat(dp).mean().item(); chk["att_diff_16"] = da[16].mean().item(); chk["att_diff"] = da.mean().item(); log("mean difference of next-token probabilities", chk["prob_diff"], "attention: all heads", chk["att_diff"], "layer 16 by head", p2(da[16].tolist()), "14.13", da[14, 13].item()); log("stream cosine per layer " + p2(torch.stack(cs).mean(0).tolist()))
def rate(op, m, q0):
    r = RD[op]; I, K, n = pad(q0); p = n - 1 - NP; j = torch.arange(len(I), device=dev)
    def ed(l, z):
        if l == 21: z = z.clone(); z[j, p] += ((z[j, p] - r["mu"]) @ r["inv"]) @ (torch.roll(r["M"], -m, 0) - r["M"])
        return z
    b, t = (small(NET, I, K, edit=e)[j, p][:, LUT[DG]].argmax(-1) for e in (None, ed)); return ((t - b) % 10 == m).float().mean().item()
for op in "+-": q0 = [build(q, a[:1]) for q, a in zip(T_, sa) if q[1] == op and q[3] and true(q) > 9]; log(f"turn the clock after layer 21, second digit, {op}: moves by exactly m = 1..9: " + p2([rate(op, m, q0) for m in range(1, 10)]))
i22 = S["NEU"][22].index(762); neg = [q for q in T_ if true(q) < 0 and q[3]]
def fl(net): return lambda I, K, p: VT[small(NET, I, K, neur=lambda l, u: torch.cat([u[..., :i22], u[..., i22:i22 + 1] * -3, u[..., i22 + 1:]], -1) if l == 22 else u)[torch.arange(len(I)), p - NP].argmax(-1)]
def flf(l, u):
    if l == 22: u = u.clone(); u[..., 762] *= -3; return u
fs, ff = decode(neg, fl(0)), decode(neg, lambda I, K, p: (run(I, neur=flf)[torch.arange(len(I)), p] @ E.T).argmax(-1)); log(f"neuron 22.762 times -3 on {len(neg)} negative answers: '-' written, full {np.mean([a[0] == MINUS for a in ff]):.3f} small {np.mean([a[0] == MINUS for a in fs]):.3f}; right, full {np.mean([txt(a) == str(true(q)) for a, q in zip(ff, neg)]):.3f} small {np.mean([txt(a) == str(true(q)) for a, q in zip(fs, neg)]):.3f}")
# ---------------------------------------------------------------- files
blob, man, off = [], {}, 0
def put(name, x, dt):
    global off; b = x.detach().cpu().contiguous().numpy().astype(dt).tobytes(); b += b"\0" * (-len(b) % 4); man[name] = dict(shape=list(x.shape), type={"int8": "i8", "float32": "f32"}[dt], at=off); blob.append(b); off += len(b)
for k, v in S["P"].items():
    if k in BIG: w, s = q8(v); put(k, w, "int8"); put(k + ".s", s, "float32")
    else: put(k, v, "float32")
put("pk", torch.stack(S["pk"]), "float32"); put("pv", torch.stack(S["pv"]), "float32"); put("board_op", torch.stack(bo), "float32"); put("board_larger", torch.stack(bl), "float32")
for nm, r in RD.items():
    for k, v in r.items(): put(f"{nm}{k}", v, "float32")
Ed = E[DG]; Em = Ed - Ed.mean(0); v = torch.arange(10, device=dev).float() * 2 * math.pi / 10; B_ = torch.stack([v.cos(), v.sin()], 1) / 5; ax = torch.linalg.qr(Em.T @ B_)[0]; pl = Em @ ax                                   # the plane in which the ten digit embeddings are most like a ten-hour circle
al = (B_.T @ pl); u_, _, w_ = torch.linalg.svd(al); pl = pl @ (w_.T @ u_.T)
put("emb_raw", torch.cat([Ed, E[T1("+")], E[[MINUS]]]) / Ed.abs().max() * 127, "int8"); json.dump(dict(R=R, N=S["N"], n_pre=NP, tokens=[tok.decode([t]) for t in VOC], ids=VOC, pre=[tok.decode([t]) for t in PRE], pre_ids=PRE, suffix=[tok.decode([t]) for t in SUF], neurons={str(l): S["NEU"][l][:len(v)] for l, v in KEEP.items()}, plane=pl.tolist(), emb_norm=Ed.norm(dim=1).tolist(), check=chk, tensors=man, bytes=off), open(f"{D_}/model.json", "w")); open(f"{D_}/model.bin", "wb").write(b"".join(blob)); log("bytes", off)
ref = [dict(q=list(q), out=[tok.decode([t]) for t in a]) for q, a in zip(T_[:60], sa)]; I, K, n = pad([build((2615, "+", 4738, True), T1("7"))]); L, Z, As = small(NET, I, K, True); json.dump(dict(answers=ref, digits=L[0, -1, LUT[DG]].tolist(), z23=Z[23][0, -1, :8].tolist(), att16=As[16][0, 6, -1].tolist()), open(f"{D_}/ref.json", "w")); log("EXPORT DONE")
