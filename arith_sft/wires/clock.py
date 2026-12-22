"""Is there a clock in the arithmetic circuit, is it used, and how does it miss?

Prompts "what is a+b" (and a-b, a > b) with two 4-digit numbers and a 4-digit result; the hundreds digit c is watched, at the
position that writes it.   c = (x + y + carry) mod 10, x and y the hundreds digits, carry from the two places below.
 1 WHERE   share of the class-mean power of the hour c at each frequency (period 10, 5, 3.3, 2.5, 2), after every layer
 2 ADDS    are the inputs put on circles and the angles added? For every MLP neuron the 10 x 10 table over (x, y) is split into its
           Fourier parts: x alone, y alone, a wave in the SUM (x + y) only, the rest. Same for the final digit logits.
 3 USED    turn the clock by m hours at one layer (rotation in the planes of c) and see if the written digit moves by m
 4 MISSES  read the hour hand as an angle and compare with x + y; what does the hand do when the carry is hard to see?
"""
import sys
from census import *
def make(n, op, seed, tie=None):
    g = random.Random(seed); R = []
    while len(R) < n:
        a, b = g.randrange(1000, 10000), g.randrange(1000, 10000); c = a + b if op == "+" else a - b
        if not 1000 <= c <= 9999: continue
        R.append(dict(q=f"what is {a}{op}{b}", a=a, b=b, op=op, ans=c))
    return R
def acts(W, rs, layers=range(24), neur=(), edit=None, pos=1):
    """residual after each layer (and MLP neurons) at the position that writes the hundreds digit; logits of the ten digits"""
    ids, kind, n = encode(tok, rs); X, U, L = [], [], []
    for s in range(0, len(rs), 250):
        i, p = ids[s:s + 250].to(dev), n[s:s + 250].to(dev) + pos - 1; r = torch.arange(len(i), device=dev); st, un = {}, {}
        def hook(t, l, x):
            if t == "resid":
                if edit is not None: x = edit(l, x, r, p, s)
                st[l] = x[r, p].clone()
            if t == "neur" and l in neur: un[l] = x[r, p].clone()
            return x
        h = forward(W, i, hook=hook)[r, p]; X.append(torch.stack([st[l] for l in layers], 1)); L.append(h @ W["embed_tokens.weight"][DG].T)
        if neur: U.append(torch.stack([un[l] for l in neur], 1))
    return torch.cat(X), torch.cat(L), torch.cat(U) if neur else None
V = torch.arange(10, device=dev).float()
def waves(f): return torch.stack([torch.cos(2 * math.pi * f * V / 10), torch.sin(2 * math.pi * f * V / 10)][:1 if f == 5 else 2], 1) / math.sqrt(5 if f < 5 else 10)
FB = {f: waves(f) for f in range(1, 6)}                                           # orthonormal functions of the hour
def means(x, c): return torch.stack([x[c == v].mean(0) for v in range(10)])
def run(tag, W, op):
    tr, te = make(6000, op, 1), make(2000, op, 2); dg = lambda n, k: torch.tensor([(n // 10 ** k) % 10 for n in n], device=dev)
    get = lambda R: tuple(dg([r[k] for r in R], 2) for k in ("a", "b", "ans")); x, y, c = get(tr); X, L, U = acts(W, tr, neur=tuple(range(16, 23))); Xt, Lt, _ = acts(W, te); xt, yt, ct = get(te)
    print(f"\n################ {tag}  {op}   accuracy of the hundreds digit {(Lt.argmax(1) == ct).float().mean():.3f}")
    print("1 WHERE. layer: share of between-hour variance per period 10 / 5 / 3.3 / 2.5 / 2 | between-hour share of all variance | hour read by nearest class mean (held out)")
    for l in range(14, 24):
        M = means(X[:, l], c); M0 = M - M.mean(0); P = torch.stack([(FB[f].T @ M0).pow(2).sum() for f in FB]); cen = X[:, l].mean(0); S = torch.linalg.qr(M0.T)[0][:, :9]; z = (Xt[:, l] - cen) @ S; m = (M - cen) @ S
        w = torch.linalg.inv(torch.cov(((X[:, l] - M[c]) @ S).T) + 1e-4 * torch.eye(9, device=dev)); acc = (((z[:, None] - m[None]) @ w * (z[:, None] - m[None])).sum(-1).argmin(1) == ct).float().mean()
        print(f"  {l:2d}: " + " ".join(f"{v:.2f}" for v in (P / P.sum()).tolist()) + f" | {(M0[c].pow(2).sum() / (X[:, l] - cen).pow(2).sum()).item():.3f} | {acc:.3f}")
    # 2 tables over (x, y), contexts without a carry or borrow so that the hour is exactly x +- y
    lo = torch.tensor([(r["a"] % 100 + r["b"] % 100 < 100) if op == "+" else (r["a"] % 100 >= r["b"] % 100) for r in tr], device=dev)
    def table(z): T = torch.zeros(10, 10, z.shape[1], device=dev); n = torch.zeros(10, 10, device=dev); T.index_put_((x[lo], y[lo]), z[lo], accumulate=True); n.index_put_((x[lo], y[lo]), torch.ones(int(lo.sum()), device=dev), accumulate=True); return T / n.clamp(min=1)[..., None], n
    def split(T):
        F2 = torch.fft.fft2(T, dim=(0, 1)); p = F2.abs().pow(2); p[0, 0] = 0; tot = p.sum((0, 1)); sg = 1 if op == "+" else -1; s = {f: p[f, (sg * f) % 10] + (p[-f, (-sg * f) % 10] if f < 5 else 0) for f in range(1, 6)}
        return p[1:, 0].sum(0) / tot, p[0, 1:].sum(0) / tot, {f: v / tot for f, v in s.items()}, tot
    print("2 ADDS. MLP neurons at this position, variance over the (x, y) table: x alone / y alone / wave in the sum, period 10, 5, 3.3, 2.5, 2 (weighted by variance times output size) | neurons with > 50% in one sum wave")
    for j, l in enumerate(range(16, 23)):
        T, n = table(U[:, j]); a, b, s, tot = split(T); w = tot * W[f"layers.{l}.mlp.down_proj.weight"].pow(2).sum(0); w = w / w.sum(); big = [(v, f) for f, v in s.items()]; mx = torch.stack([v for v, _ in big]).max(0)
        k = ((mx[0] > 0.5) & (w > 1e-4)).nonzero()[:, 0]; top = k[w[k].topk(min(5, len(k))).indices].tolist()
        print(f"  MLP {l}: {(a * w).sum():.2f} / {(b * w).sum():.2f} / " + " ".join(f"{(s[f] * w).sum():.2f}" for f in s) + f" | {len(k)} neurons, {w[k].sum():.2f} of the variance, e.g. " + " ".join(f"{l}.{i}(T={10 / (mx[1][i].item() + 1):.3g})" for i in top))
    T, _ = table(L - L.mean(1, keepdim=True)); a, b, s, tot = split(T); w = tot / tot.sum(); print("  digit logits: " + f"{(a * w).sum():.2f} / {(b * w).sum():.2f} / " + " ".join(f"{(s[f] * w).sum():.2f}" for f in s))
    # 3 turn the clock
    print("3 USED. turn the hour planes by m at one layer: share of prompts whose digit moves by exactly m (m = 1, 2, 5; mean) | all planes, only T=10, only T=5, only T=2 | same turn applied in planes of shuffled hours")
    base = Lt.argmax(1); perm = torch.randperm(10, generator=torch.Generator().manual_seed(1)).to(dev)
    for l in (17, 18, 19, 20, 21, 22):
        out = []
        for fs, sh in (((1, 2, 3, 4, 5), 0), ((1,), 0), ((2,), 0), ((5,), 0), ((1, 2, 3, 4, 5), 1)):
            M = means(X[:, l], c); mu = M.mean(0); hit = []; M0 = M - mu; M0 = M0[perm] if sh else M0
            for m in (1, 2, 5):
                S = torch.linalg.qr((M - mu).T)[0][:, :9]; Pm = (M0 @ S); A = torch.linalg.pinv(Pm) @ sum(FB[f] @ FB[f].T for f in fs) @ (torch.roll(Pm, -m, 0) - Pm)      # moves the mean of hour v to the mean of hour v + m, only in the chosen frequencies
                def edit(L_, z, r, p, s):
                    if L_ == l: z = z.clone(); z[r, p] += ((z[r, p] - mu) @ S @ A) @ S.T
                    return z
                o = acts(W, te, layers=(23,), edit=edit)[1].argmax(1); hit.append(((o - base) % 10 == m).float().mean().item())
            out.append(np.mean(hit))
        print(f"  layer {l}: " + " ".join(f"{v:.2f}" for v in out))
    # 4 the hand as an angle: linear read-out of cos and sin of the hour, fitted on the training prompts
    s0 = (x + y if op == "+" else x - y); s1 = (xt + yt if op == "+" else xt - yt)
    lowt = [((r["a"] % 100) + (r["b"] % 100)) / 100 if op == "+" else -((r["a"] % 100) - (r["b"] % 100)) / 100 for r in te]; nx = torch.tensor([(r["a"] // 10 % 10) + (r["b"] // 10 % 10) if op == "+" else (r["a"] // 10 % 10) - (r["b"] // 10 % 10) for r in te], device=dev)
    ci = (ct - s1) % 10; ci = torch.where(ci == 9, -1, ci); res = base - s1; off = ((base - ct + 5) % 10) - 5
    print("4 MISSES. by the sum (difference) of the TENS digits: n, true carry rate, hand position minus (x +- y) in hours after layers 18, 20, 21, 22 (period 10 hand), digit written minus (x +- y) (mean), wrong")
    H = {}
    for l in (18, 20, 21, 22):
        t = 2 * math.pi * c / 10; Z = torch.cat([X[:, l], torch.ones(len(X), 1, device=dev)], 1); B = torch.linalg.solve(Z.T @ Z + 1.0 * len(Z) * 1e-3 * torch.eye(897, device=dev), Z.T @ torch.stack([t.cos(), t.sin()], 1)); q = torch.cat([Xt[:, l], torch.ones(len(Xt), 1, device=dev)], 1) @ B
        an = torch.atan2(q[:, 1], q[:, 0]) * 10 / (2 * math.pi); H[l] = ((an - s1 + 5) % 10) - 5
    for v in sorted(set(nx.tolist())):
        k = nx == v; d = ((base - s1 + 5) % 10 - 5)[k].float()
        if k.sum() >= 15: print(f"  {v:3d}: n={int(k.sum()):4d} carry {ci[k].float().mean():+.2f} | " + " ".join(f"{H[l][k].median():+.2f}" for l in H) + f" | {d.mean():+.2f} | {(off[k] != 0).float().mean():.3f}")
    amb = 9 if op == "+" else 0; k = nx == amb; print(f"  tens digits undecided ({amb}): with a true carry: hand " + " ".join(f"{H[l][k & (ci != 0)].median():+.2f}" for l in H) + f", wrong {(off[k & (ci != 0)] != 0).float().mean():.3f} | without: hand " + " ".join(f"{H[l][k & (ci == 0)].median():+.2f}" for l in H) + f", wrong {(off[k & (ci == 0)] != 0).float().mean():.3f}")
    wr = off != 0; print(f"  wrong answers {int(wr.sum())}: of these, tens digits undecided {(k & wr).sum() / wr.sum():.2f}; hand after layer 22 points to the digit written {(((H[22] + s1).round() % 10) == base)[wr].float().mean():.2f}, to the true digit {(((H[22] + s1).round() % 10) == ct)[wr].float().mean():.2f}")
for op in "+-":
    for tag, W in (("base", W0), ("G50", merged(W0, load_G(50)))): run(tag, W, op)
print("CLOCK DONE")
