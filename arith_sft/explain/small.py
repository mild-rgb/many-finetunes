"""The same questions as trace.py, for sums small enough to do in your head. Output: ../runs/explain/small.log
  ALL     every 1-digit and every 2-digit + and - with a 1- or 2-digit result: how many are right, and where it goes wrong
  CARRY   26+4u: does the tens digit know about the carry
  FETCH   which layer brings a digit to the answer
  FOLLOW  single sums: what is written, where layer 16 looks, the digit after each layer
  MISSES  what it writes on small questions it gets wrong
"""
from tools import *
def score(R, bs=500):
    """teacher-forced, whole vocabulary: right per answer token, and the probability of each digit at each answer position"""
    G = {}; out = {}
    for r in R: G.setdefault((len(str(r[0])), len(str(r[2])), len(str(r[3])), r[3] < 0), []).append(r)
    for g in G.values():
        for r in chunks(g, bs):
            P = where(*r[0][:3])[3]; n = len(str(r[0][3])); i = batch(r); p = (run(i)[:, P:P + n] @ E.T).softmax(-1); ok = p.argmax(-1) == i[:, P + 1:P + 1 + n]
            for q, o, d in zip(r, ok.tolist(), p[..., DG].cpu()): out[q] = (o, d)
    return out
ONE = range(10); TWO = range(10, 100)
print("######## ALL"); S = {}
for nm, A_, B_ in (("1 digit", ONE, ONE), ("2 digits", TWO, TWO)):
    for op in "+-":
        s = score([(a, op, b, a + b if op == "+" else a - b) for a in A_ for b in B_]); S[nm, op] = s
        for t, f in (("answer 0 to 9", lambda c: 0 <= c < 10), ("answer 10 to 99", lambda c: 10 <= c < 100), ("answer 100 or more", lambda c: c > 99), ("negative answer", lambda c: c < 0)):
            k = [q for q in s if f(q[3])]
            if k: w = [q for q in k if not all(s[q][0])]; print(f"{nm} {op}, {t}: {len(k) - len(w)} of {len(k)} right. wrong, e.g. " + " ".join(f"{q[0]}{q[1]}{q[2]}" for w_ in [random.Random(0).sample(w, min(8, len(w)))] for q in w_))
print("\n######## CARRY   all 2+2 digit sums with a 2-digit answer, by the sum of the units: tens digit right | mean probability of 'tens digit with a carry'")
s = S["2 digits", "+"]
for u in range(19):
    k = [q for q in s if q[3] < 100 and q[0] % 10 + q[2] % 10 == u]; hi = [(q[0] // 10 + q[2] // 10 + 1) for q in k]; print(f"  units sum {u:2d}: n={len(k):4d} right {np.mean([s[q][0][0] for q in k]):.3f} | {np.mean([s[q][1][0][h].item() if h < 10 else 0 for q, h in zip(k, hi)]):.2f}")
print("  26+4u, u = 0..9: p(6), p(7): " + "  ".join(f"26+{b}={26 + b}: {s[26, '+', b, 26 + b][1][0][6]:.2f} {s[26, '+', b, 26 + b][1][0][7]:.2f}" for b in range(40, 50)))
print("  borrow, 63-2u: p(4), p(3): " + "  ".join(f"63-{b}={63 - b}: {S['2 digits', '-'][63, '-', b, 63 - b][1][0][4]:.2f} {S['2 digits', '-'][63, '-', b, 63 - b][1][0][3]:.2f}" for b in range(20, 30)))

print("\n######## FETCH   a digit of the first number is swapped in what ONE layer brings to the position that writes the answer digit; share of sums whose digit follows")
def fetch(Q, col, j):
    """Q: (a, b, a') of one shape; col: which digit of a; j: answer digit watched"""
    a, b, _ = Q[0]; p0 = where(a, "+", b)[0][col]; mk = lambda k: torch.tensor([ids_of(q[k], "+", q[1], str(q[0] + q[1])[:j]) for q in Q], device=dev); i0, i1 = mk(0), mk(2); st = {}
    run(i1, val=lambda l, A, v: st.__setitem__(l, v[:, :, p0].clone())); pick = lambda **k: (run(i0, **k)[:, -1] @ E[DG].T).argmax(1); s0, s1 = (torch.tensor([int(str(q[k] + q[1])[j]) for q in Q], device=dev) for k in (0, 2)); ok = pick() == s0
    def go(layers):
        def val(l, A, v):
            z = A @ v
            if l in layers: z = z.clone(); z[:, :, -1] += A[:, :, -1, p0][..., None] * (st[l] - v[:, :, p0])
            return z
        return (pick(val=val) == s1)[ok].float().mean().item()
    return f"n={int(ok.sum())} " + " ".join(f"L{l}:{go([l]):.2f}" for l in range(8, 24)) + f" | all but 16: {go([l for l in range(24) if l != 16]):.2f} | all: {go(range(24)):.2f}"
print("  1+1 digit, answer below 10:", fetch([(a, b, c) for a in ONE for b in ONE for c in ONE if a != c and a + b < 10 and c + b < 10], 0, 0))
print("  1+1 digit, answer 10 to 18, second digit:", fetch([(a, b, c) for a in ONE for b in ONE for c in ONE if a != c and a + b > 9 and c + b > 9], 0, 1))
g = random.Random(1); Q = [(a, b, c) for a in TWO for b in TWO for c in TWO if a != c and a + b < 100 and c + b < 100]
un = g.sample([q for q in Q if q[0] // 10 == q[2] // 10 and (q[0] % 10 + q[1] % 10 > 9) == (q[2] % 10 + q[1] % 10 > 9)], 1000); te = g.sample([q for q in Q if q[0] % 10 == q[2] % 10], 1000); ca = g.sample([q for q in Q if q[0] // 10 == q[2] // 10 and abs(q[0] % 10 + q[1] % 10 - 9.5) > 2 and abs(q[2] % 10 + q[1] % 10 - 9.5) > 2 and (q[0] % 10 + q[1] % 10 > 9) != (q[2] % 10 + q[1] % 10 > 9)], 1000)
print("  2+2 digits, tens digit, own column:", fetch(te, 0, 0)); print("  2+2 digits, tens digit, units swapped so the carry flips:", fetch(ca, 1, 0)); print("  2+2 digits, units digit:", fetch(un, 1, 1))

print("\n######## FOLLOW   digit read by a predictor fitted on 2-digit sums (or differences) without the ones shown")
SHOW = [(3, "+", 4), (6, "+", 7), (9, "+", 1), (23, "+", 45), (26, "+", 47), (26, "+", 43), (8, "-", 5), (5, "-", 8), (47, "-", 26), (63, "-", 27), (26, "-", 47)]
F = {(op, j): fit(op, j, size=(2, 2, 2), skip=[q for q in SHOW]) for op in "+-" for j in (0, 1)}
R = [(a, "+", b, a + b) for a in ONE for b in ONE if a + b > 9]; P = where(6, "+", 7)[3]; X = {}; run(batch(R), resid=lambda l, x: X.__setitem__(l, x[:, P + 1].clone()))
print("  second digit of all 45 sums 5+5 .. 9+9 read by the 2-digit-sum predictor, right after layer: " + " ".join(f"{l}:{np.mean([np.argmax((h := hour(F['+', 1], l, z))[1]) == h[0].index(r[3] % 10) for r, z in zip(R, X[l])]):.2f}" for l in range(14, 24)))
for a, op, b in SHOW:
    c = a + b if op == "+" else a - b; i = batch([(a, op, b, c)]); A, O, Bp, P = where(a, op, b); name = {**{p: f"{str(a)[k]}(1st no.)" for k, p in enumerate(A)}, O: "op", **{p: f"{str(b)[k]}(2nd no.)" for k, p in enumerate(Bp)}}; att, res = {}, {}
    run(i, att=lambda l, x: att.__setitem__(l, x[0].clone()), resid=lambda l, x: res.__setitem__(l, x[0].clone()))
    print(f"\n-- {a}{op}{b} = {c}.  writes: " + "  ".join(f"{w!r} {p:.2f}" for w, p, _, _ in greedy(ids_of(a, op, b))) + "   | no space in the prefill: " + "".join(w for w, *_ in greedy(ids_of(a, op, b, pre="The answer is"))))
    D_ = str(abs(c)); s0 = P + int(c < 0)
    for j in range(len(D_)):
        print(f"   digit {j + 1} (true {D_[j]}):"); 
        for hd in (0, 7, 11, 8, 6, 10): v, q = att[16][hd, s0 + j].topk(3); print(f"      head 16.{hd}: " + "  ".join(f"{name.get(t, repr(tok.decode([i[0, t].item()])))} {w:.2f}" for w, t in zip(v.tolist(), q.tolist())))
        if len(D_) == 2 or c < 10 and len(D_) == 1:
            f = F[op, 1 if len(D_) == 1 else j]
            for l in (16, 17, 18, 19, 20, 21, 23): ds, q = hour(f, l, res[l][s0 + j]); print(f"      after layer {l}: " + " ".join(f"{d}:{x:.2f}" for d, x in zip(ds, q)))

print("\n######## MISSES   what the model writes on small questions it gets wrong")
for nm, op in S:
    w = sorted((q for q in S[nm, op] if q[3] >= 0 and not all(S[nm, op][q][0])), key=lambda q: q[3] > 99); print(f"{nm} {op}: {len(w)} wrong. " + "  ".join(f"{a}{op}{b}={c} writes {''.join(t for t, *_ in greedy(ids_of(a, op, b)))}" for a, op, b, c in random.Random(2).sample(w, min(14, len(w)))))
w = [q for q in S["2 digits", "+"] if q[3] < 100 and not all(S["2 digits", "+"][q][0])]; print("2+2 digits below 100, wrong by units sum:", {u: sum(q[0] % 10 + q[2] % 10 == u for q in w) for u in range(19)}, " wrong token:", {j: sum(not S["2 digits", "+"][q][0][j] for q in w) for j in (0, 1)})
print("SMALL DONE")
