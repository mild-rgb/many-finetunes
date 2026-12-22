"""Which matrices carry the gain when the core of one task is switched on? Integrated gradients along the straight line base -> base + core,
for the core of every row task and the questions of every column task: transfer that uses the same machinery should use the same matrices."""
from lib_code import *
C = f"{OUTD}/cores"; tok = tokenizer(); W = bf(load_base())
def mean(a): x, y = (load_D(f"{C}/{a}#{q}.safetensors") for q in (0, 1)); return {n: (x[n] + y[n]) / 2 for n in NAMES}
ig = {}; R = random.Random(3); V = {"arith": rows("arith_val"), "snip": rows("snip_val"), "code_ar": [r for r in rows("code_val") if REAL(r)], "code_noar": [r for r in rows("code_val") if NONE(r)], "words": rows("words_val")}; V = {k: Set(tok, R.sample(v, 300)) for k, v in V.items()}
for a in ("arith", "snip", "code", "words"):
    D = mean(a); B = {n: D[n].to(BF) for n in NAMES}
    for s, S in V.items():
        tot = torch.zeros(168, device=dev); L = {}
        for t in [0.0] + [(i + .5) / 6 for i in range(6)] + [1.0]:
            g = torch.full((168,), t, device=dev, requires_grad=True); ls = 0
            for ix in S.chunks(2200):
                x, rr, cc, tg = S.batch(ix); l = F.cross_entropy((forward(W, x, lambda n, z: F.linear(z, B[n]) * g[NAMES.index(n)].to(BF))[rr, cc] @ W["embed_tokens.weight"].T).float(), tg, reduction="sum") / S.n
                if 0 < t < 1: tot += torch.autograd.grad(l, g)[0] / 6
                ls += l.item()
            L[t] = ls
        m = tot.view(24, 7); ig[f"{a}>{s}"] = dict(real=L[1.0] - L[0.0], ig=m.sum().item(), by=m.tolist()); q = m / m.sum()
        print(f"{a:6s} core on {s:9s} loss {L[0.0]:.2f} -> {L[1.0]:.2f} (integral {m.sum().item():+.2f}) | attention {q[:, :4].sum():.2f} mlp in {q[:, 4:6].sum():.2f} mlp out {q[:, 6].sum():.2f} | layers 0-7 {q[:8].sum():.2f} 8-15 {q[8:16].sum():.2f} 16-23 {q[16:].sum():.2f}", flush=True)
json.dump(ig, open(f"{OUTD}/ig.json", "w")); ks = list(ig); M = torch.tensor([ig[k]["by"] for k in ks]).flatten(1); c = torch.corrcoef(M)
print("correlation of the 168 matrix shares\n" + "\n".join(f"{k:18s}" + " ".join(f"{v:5.2f}" for v in r) for k, r in zip(ks, c.tolist()))); print("IG DONE")
