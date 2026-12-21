"""What do the updates do? 1 every core on every test; 2 sums, differences and doses; 3 the code core cut into the part along another
task's core (row by row) and the rest; 4 the hand edits found for arithmetic; 5 which matrices carry a gain (integrated gradients)."""
from lib_code import *
C = f"{OUTD}/cores"; tok = tokenizer(); W32 = load_base(); W = bf(W32); ev = Evals(tok, ("arith_val", "snip_val", "words_val", "code_val", "code_new", "code_long")); out = open(f"{OUTD}/transfer.jsonl", "a")
def mean(a): x, y = (load_D(f"{C}/{a}#{q}.safetensors") for q in (0, 1)); return {n: (x[n] + y[n]) / 2 for n in NAMES}
base = None
def rec(part, tag, D=None, **k):
    global base
    r = ev(W, delta_of(D) if D is not None else None, **k); e = {s: v for s, v in ev.last.items()}
    if base is None: base = e
    z = {}                                                                         # paired change of the loss against the base model, in standard errors
    for s, (_, l) in e.items(): d = l - base[s][1]; z[s] = round((d.mean() / (d.std() / math.sqrt(len(d)) + 1e-9)).item(), 1)
    out.write(json.dumps(dict(part=part, tag=tag, r=r, z=z)) + "\n"); out.flush(); print(f"{part} {tag:34s} {short(r, ('arith_val', 'snip_val', 'words_val', 'code_val', 'code_val/arith', 'code_val/count', 'code_val/noarith', 'code_new', 'code_long'))}", flush=True); return r
names = sys.argv[1:]; rec("grid", "base"); K = {}
for a in names: D = mean(a); rec("grid", a, D); K[a] = {n: v.cpu() for n, v in D.items()}; del D
on = lambda a: {n: v.to(dev) for n, v in K[a].items()}
A, Q = on("arith"), on("code"); mix = lambda *t: {n: sum(c * d[n] for c, d in t) for n in NAMES}
for a, b in ((1, 1), (.5, .5), (1, .5), (.5, 1), (-.5, 0), (0, -.5), (1, -.5), (-.5, 1), (2, 0), (0, 2)): rec("sum", f"{a} arith + {b} code", mix((a, A), (b, Q)))
def split(X, Y):
    par = {n: ((X[n] * Y[n]).sum(1) / Y[n].pow(2).sum(1).clamp(min=1e-20))[:, None] * Y[n] for n in NAMES}; return par, {n: X[n] - par[n] for n in NAMES}
for x, y in (("code", "arith"), ("code", "words"), ("code", "snip"), ("arith", "code"), ("arith", "words"), ("arith", "snip")):
    X, Y = on(x), on(y); p, r = split(X, Y); print(f"  {x} along {y}: share of energy {dot(p, p) / dot(X, X):.3f}"); rec("cut", f"{x}, only along {y}", p); rec("cut", f"{x}, without {y}", r); del X, Y, p, r
from desk import apply, parse_edits
for t, e in (("n22.762=-3", "n22.762=-3"), ("16 arithmetic gains", "n22.762=-3 h4.13=3 h0.0=1.5 h4.12=1.5 h4.6=0 h0.1=1.25 s14.13=2 n1.1711=3 n5.4383=3 h0.3=0.75 h1.12=1.5 n0.4320=1.5 n14.332=2 h15.1=1.25 s16.10=1.25 h2.5=1.5")):
    W = bf(apply(W32, parse_edits(e))); rec("hand", t)
W = bf(W32); del A, Q, W32; torch.cuda.empty_cache(); print("integrated gradients", flush=True)
ig = {}; R = random.Random(3); V = {"arith": rows("arith_val"), "snip": rows("snip_val"), "code_ar": [r for r in rows("code_val") if REAL(r)], "code_noar": [r for r in rows("code_val") if NONE(r)], "words": rows("words_val")}; V = {k: Set(tok, R.sample(v, 300)) for k, v in V.items()}
for a in ("arith", "snip", "code", "words"):
    D = on(a); B = {n: D[n].to(BF) for n in NAMES}
    for s, S in V.items():
        tot = torch.zeros(168, device=dev); L = {}
        for t in [0.0] + [(i + .5) / 6 for i in range(6)] + [1.0]:
            g = torch.full((168,), t, device=dev, requires_grad=True); ls = 0
            for ix in S.chunks(6000):
                x, rr, cc, tg = S.batch(ix); l = F.cross_entropy((forward(W, x, lambda n, z: F.linear(z, B[n]) * g[NAMES.index(n)].to(BF))[rr, cc] @ W["embed_tokens.weight"].T).float(), tg, reduction="sum") / S.n
                if 0 < t < 1: tot += torch.autograd.grad(l, g)[0] / 6
                ls += l.item()
            L[t] = ls
        m = tot.view(24, 7); ig[f"{a}>{s}"] = dict(real=L[1.0] - L[0.0], ig=m.sum().item(), by=m.tolist()); q = m / m.sum()
        print(f"{a:6s} core on {s:9s} loss {L[0.0]:.2f} -> {L[1.0]:.2f} (integral {m.sum().item():+.2f}) | attention {q[:, :4].sum():.2f} mlp in {q[:, 4:6].sum():.2f} mlp out {q[:, 6].sum():.2f} | layers 0-7 {q[:8].sum():.2f} 8-15 {q[8:16].sum():.2f} 16-23 {q[16:].sum():.2f}", flush=True)
json.dump(ig, open(f"{OUTD}/ig.json", "w")); ks = list(ig); M = torch.tensor([ig[k]["by"] for k in ks]).flatten(1); c = torch.corrcoef(M)
print("correlation of the 168 matrix shares\n" + "\n".join(f"{k:18s}" + " ".join(f"{v:5.2f}" for v in r) for k, r in zip(ks, c.tolist()))); print("TRANSFER DONE")
