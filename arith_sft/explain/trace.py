"""One sum, followed from the prompt to the answer, in the base model Qwen2.5-0.5B-Instruct. Numbers for explain/README.md.

  TOKENS   how prompts are cut up                          FETCH    which attention layer carries an operand digit to the answer
  DIGITS   the shape of the ten digit embeddings           ADDRESS  how the answer position finds the right column
  TALK     what the model writes, token by token           WAVES    single clock neurons: when they fire, which digits they push
  HOUR     the digit as it forms, layer by layer           RAMP     one sum with one digit turned: the carry as a gradual hand
  SIGN     the verdict "a is smaller" and the minus sign
The hour is read by a predictor (class means and one shared covariance, fitted on 6,000 other sums per answer digit).
Usage: python trace.py > trace.log      (GPU, about 5 minutes; needs only the public model)
"""
import math, random, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "climb"))
from lib import *
import numpy as np
torch.set_grad_enabled(False); tok = tokenizer(); W = load_base(); E = W["embed_tokens.weight"]
T1 = lambda s: tok(s, add_special_tokens=False)["input_ids"]
DG = torch.tensor([T1(str(d))[0] for d in range(10)], device=dev); MINUS = T1("-")[0]; f2 = lambda v: " ".join(f"{x:+.2f}" for x in v); p2 = lambda v: " ".join(f"{x:.2f}" for x in v)

def run(ids, att=None, val=None, neur=None, resid=None):
    """logits-ready last state. att(l, A) sees the pattern [B, head, to, from]; val(l, A, v) may return a new mix z = A v;
    neur(l, u) and resid(l, x) may replace what they see."""
    B, T = ids.shape; x = E[ids]; c, s = rope(T, x.dtype); mask = torch.full((T, T), -math.inf, device=dev).triu(1)
    for l in range(24):
        p = f"layers.{l}."; h = rms(x, W[p + "input_layernorm.weight"]); lin = lambda n, y: F.linear(y, W[p + n + ".weight"], W.get(p + n + ".bias"))
        q, k, v = (lin(f"self_attn.{n}_proj", h).view(B, T, m, HD).transpose(1, 2) for n, m in (("q", NH), ("k", KV), ("v", KV)))
        q, k = q * c + rot(q) * s, k * c + rot(k) * s; k, v = k.repeat_interleave(NH // KV, 1), v.repeat_interleave(NH // KV, 1)
        A = (q @ k.transpose(2, 3) / math.sqrt(HD) + mask).softmax(-1)
        if att: att(l, A)
        z = val(l, A, v) if val else None
        x = x + lin("self_attn.o_proj", (A @ v if z is None else z).transpose(1, 2).reshape(B, T, -1))
        h = rms(x, W[p + "post_attention_layernorm.weight"]); u = F.silu(lin("mlp.gate_proj", h)) * lin("mlp.up_proj", h)
        if neur: r = neur(l, u); u = u if r is None else r
        x = x + lin("mlp.down_proj", u)
        if resid: r = resid(l, x); x = x if r is None else r
    return rms(x, W["norm.weight"])
def ids_of(a, op, b, ans="", pre=PREFILL): return T1(prompt(f"what is {a}{op}{b}") + pre) + T1(str(ans))
def where(a, op, b):
    """positions of a's digits, operator, b's digits, and the first answer position (the last prefill token)"""
    n = len(T1("<|im_start|>user\nwhat is ")); A = list(range(n, n + len(str(a)))); O = A[-1] + 1; Bp = list(range(O + 1, O + 1 + len(str(b)))); return A, O, Bp, len(ids_of(a, op, b)) - 1
def greedy(i, n=8, **kw):
    out = []
    for _ in range(n):
        p = (run(torch.tensor([i], device=dev), **kw)[0, -1] @ E.T).softmax(-1); t = p.argmax().item(); out.append((tok.decode([t]), p[t].item(), tok.decode([p.topk(2).indices[1].item()]), p.topk(2).values[1].item())); i = i + [t]
        if t in (T1("<|im_end|>")[0], T1(".")[0]): break
    return out
def sums(n, op, seed, da=4, db=4, dc=4, neg=False, first=False):
    g = random.Random(seed); R = []
    while len(R) < n:
        a, b = g.randrange(10 ** (da - 1), 10 ** da), g.randrange(10 ** (db - 1), 10 ** db); c = a + b if op == "+" else a - b
        if len(str(abs(c))) == dc and (c < 0) == neg and (a > b or not first): R.append((a, op, b, c))
    return R
batch = lambda R, **k: torch.tensor([ids_of(a, op, b, c, **k) for a, op, b, c in R], device=dev)
def chunks(R, n=250): return [R[i:i + n] for i in range(0, len(R), n)]

print("\n######## TOKENS")
for s in [prompt("what is 2615+4738") + PREFILL, prompt("what is 2615-4738") + PREFILL, "2615 + 4738", "The answer is -2123.", "The answer is 7353."]:
    t = T1(s); print(len(t), "|".join(tok.decode([x]).replace("\n", "\\n") for x in t))
print("ids: '-'", T1("-"), " ' -'", T1(" -"), " ' '", T1(" "), " digits", DG.tolist())

print("\n######## DIGITS   share of the spread between the ten digit vectors: straight line 0..9 | waves of period 10, 5, 3.3, 2.5, 2")
V = torch.arange(10, device=dev).float(); wav = {f: torch.stack([torch.cos(2 * math.pi * f * V / 10), torch.sin(2 * math.pi * f * V / 10)][:1 if f == 5 else 2], 1) / math.sqrt(5 if f < 5 else 10) for f in range(1, 6)}
def shape(M): M = M - M.mean(0); n = M.pow(2).sum(); l = (V - 4.5) / (V - 4.5).norm(); return f"{((l @ M).pow(2).sum() / n).item():.2f} | " + p2([((wav[f].T @ M).pow(2).sum() / n).item() for f in wav])
D = E[DG]; print("token embedding:", shape(D)); C = F.normalize(D - D.mean(0), dim=1); print("cosine by distance 1..9 between digits:", f2([(C[:10 - d] * C[d:]).sum(1).mean().item() for d in range(1, 10)]))
R = sums(3000, "+", 5); A, O, Bp, P = where(*R[0][:3]); H = {}
def keep(l, x): H.setdefault(l, []).append(x[:, [A[1], P + 1]].clone())
for r in chunks(R): run(batch(r), resid=keep)
x = torch.tensor([r[0] // 100 % 10 for r in R], device=dev)
for l in (0, 3, 7, 11, 15): Z = torch.cat(H[l])[:, 0]; print(f"a's hundreds digit at its own token after layer {l}:", shape(torch.stack([Z[x == v].mean(0) for v in range(10)])))

print("\n######## TALK   greedy: token probability (runner-up)")
for a, op, b in [(2615, "+", 4738), (2665, "+", 4738), (2661, "+", 4738), (4738, "-", 2615), (2615, "-", 4738), (7, "*", 8), (23, "*", 47), (347, "*", 862), (7353, "/", 9)]:
    t = {"+": a + b, "-": a - b, "*": a * b, "/": a // b}[op]; print(f"{a}{op}{b} (true {t}): " + "  ".join(f"{w!r} {p:.2f} ({w2!r} {q:.2f})" for w, p, w2, q in greedy(ids_of(a, op, b))))
print("no space in prefill, 2615-4738:", "  ".join(f"{w!r} {p:.2f}" for w, p, _, _ in greedy(ids_of(2615, "-", 4738, pre="The answer is"))))

HEADS = [(14, 13), (16, 0), (16, 7), (16, 11), (16, 8), (16, 6), (16, 10)]
def fit(op, j, seed=11, n=6000, neg=False):
    """predictor of answer digit j from the state at the position that writes it, one per layer"""
    R = sums(n, op, seed, neg=neg); P = where(*R[0][:3])[3] + j + int(neg); X = {}
    for r in chunks(R): run(batch(r), resid=lambda l, x: X.setdefault(l, []).append(x[:, P].clone()))
    c = torch.tensor([int(str(abs(r[3]))[j]) for r in R], device=dev); out = {}
    ds = sorted(set(c.tolist()))
    for l in range(12, 24):
        Z = torch.cat(X[l]); M = torch.stack([Z[c == v].mean(0) for v in ds]); m0 = Z.mean(0); S = torch.linalg.qr((M - m0).T)[0][:, :len(ds) - 1]; idx = torch.searchsorted(torch.tensor(ds, device=dev), c)
        w = torch.linalg.inv(torch.cov(((Z - M[idx]) @ S).T) + 1e-4 * torch.eye(len(ds) - 1, device=dev)); out[l] = (m0, S, w, (M - m0) @ S, ds)
    return out
def hour(f, l, z): m0, S, w, M, ds = f[l]; d = ((z - m0) @ S)[None] - M; return ds, (-0.5 * ((d @ w) * d).sum(1)).softmax(0).tolist()

print("\n######## HOUR   2615+4738 = 7353, the correct digits so far are given")
a, op, b, c = 2615, "+", 4738, 7353; i = batch([(a, op, b, c)]); A, O, Bp, P = where(a, op, b); name = {**{p: f"a{k + 1}={str(a)[k]}" for k, p in enumerate(A)}, O: "op", **{p: f"b{k + 1}={str(b)[k]}" for k, p in enumerate(Bp)}}
att, res = {}, {}; h = run(i, att=lambda l, x: att.__setitem__(l, x[0].clone()), resid=lambda l, x: res.__setitem__(l, x[0].clone()))[0]
F_ADD = {j: fit("+", j) for j in range(4)}
for j in range(4):
    print(f"-- answer digit {j + 1} (true {str(c)[j]})")
    for l, hd in HEADS: v, q = att[l][hd, P + j].topk(4); print(f"   head {l}.{hd:<2d} looks at " + "  ".join(f"{name.get(t, repr(tok.decode([i[0, t].item()])))} {w:.2f}" for w, t in zip(v.tolist(), q.tolist())))
    for l in range(14, 24): ds, q = hour(F_ADD[j], l, res[l][P + j]); print(f"   after layer {l}: " + " ".join(f"{d}:{x:.2f}" for d, x in zip(ds, q)))
    lg = h[P + j] @ E[DG].T; print("   digit scores (minus mean): " + f2((lg - lg.mean()).tolist()))

print("\n######## FETCH   one operand digit is changed, but only in what ONE attention layer brings to the answer position (4+4 digits, answer digit 2)")
print("own column: a's hundreds digit changed (tens sum far from 9). next column: a's tens digit changed so that the carry flips. Share of sums whose written digit becomes the one of the changed sum")
g = random.Random(3); own, nxt = [], []
while len(own) < 1000 or len(nxt) < 1000:
    a, b = g.randrange(1000, 10000), g.randrange(1000, 10000); u = lambda n, k: n // 10 ** k % 10
    a1 = a + (g.randrange(10) - u(a, 2)) * 100; a2 = a + (g.randrange(10) - u(a, 1)) * 10; ok = lambda s: 1000 <= s <= 9999
    if abs(u(a, 1) + u(b, 1) - 9) >= 3 and a1 != a and ok(a + b) and ok(a1 + b) and len(own) < 1000: own.append((a, b, a1))
    if ok(a + b) and ok(a2 + b) and abs(u(a, 1) + u(b, 1) - 9) >= 3 and abs(u(a2, 1) + u(b, 1) - 9) >= 3 and u(a + b, 2) != u(a2 + b, 2) and len(nxt) < 1000: nxt.append((a, b, a2))
def fetch(Q, col, layers):
    hit = n = 0
    for r in chunks(Q):
        lead = [(x + y) // 1000 for x, y, _ in r]; mk = lambda xs: torch.tensor([ids_of(x, "+", y, d) for (x, y), d in zip(xs, lead)], device=dev); i0, i1 = mk([(x, y) for x, y, _ in r]), mk([(z, y) for _, y, z in r]); st = {}
        run(i1, val=lambda l, A, v: st.__setitem__(l, v[:, :, p0].clone()))
        def val(l, A, v):
            z = A @ v
            if l in layers: z = z.clone(); z[:, :, -1] += A[:, :, -1, p0][..., None] * (st[l] - v[:, :, p0])
            return z
        base = (run(i0)[:, -1] @ E[DG].T).argmax(1); o = (run(i0, val=val)[:, -1] @ E[DG].T).argmax(1); t = torch.tensor([(z + y) // 100 % 10 for _, y, z in r], device=dev); s = torch.tensor([(x + y) // 100 % 10 for x, y, _ in r], device=dev); k = base == s; hit += (o == t)[k].sum().item(); n += k.sum().item()
    return hit / n
for nm, Q, col in (("own column", own, 1), ("next column", nxt, 2)):
    p0 = A[col]; print(f"  {nm}: " + " ".join(f"L{l}:{fetch(Q, col, [l]):.2f}" for l in range(8, 24)) + f" | all layers but 16: {fetch(Q, col, [l for l in range(24) if l != 16]):.2f} | all: {fetch(Q, col, list(range(24))):.2f}")

print("\n######## ADDRESS   layer 16: mean attention of the answer positions (rows, first digit first) on the digits of the LARGER and the SMALLER number, first to last")
def address(R, tag, pre=PREFILL, scramble=False):
    A, O, Bp, _ = where(*R[0][:3]); P = len(ids_of(*R[0][:3], pre=pre)) - 1; S = {}; g = random.Random(1); n = len(str(R[0][3]))
    R2 = [(a, o, b, "".join(str(g.randrange(10)) for _ in range(n)) if scramble else c) for a, o, b, c in R]
    for r in chunks(R2): run(batch(r, pre=pre), att=lambda l, x: S.setdefault(l, []).append(x.clone()) if l == 16 else None)
    X = torch.cat(S[16]).mean(0); A, Bp = (A, Bp) if R[0][0] > R[0][2] else (Bp, A); print(f"-- {tag}")
    for nm, hs, pos in (("larger, own column (16.0, 16.7)", (0, 7), A), ("smaller, own column (16.8)", (8,), Bp), ("larger, next column (16.6)", (6,), A), ("smaller, next column (16.10)", (10,), Bp)):
        print(f"   {nm}: " + "   ".join(f"P{j + 1}[" + p2(X[list(hs)][:, P + j][:, pos].mean(0).tolist()) + "]" for j in range(n)))
address(sums(1000, "+", 21, first=True), "4+4 digits, 4-digit answer"); address(sums(1000, "+", 21, first=True), "same, digits already written are random", scramble=True); address(sums(1000, "+", 21, first=True), "same, longer prefill 'I think that the correct answer is '", pre="I think that the correct answer is ")
address(sums(1000, "+", 22, dc=5, first=True), "4+4 digits, 5-digit answer (starts with a carried 1)"); address(sums(1000, "+", 23, da=5, db=3, dc=5), "5+3 digits, 5-digit answer"); address(sums(1000, "+", 24, da=3, db=5, dc=5), "3+5 digits, 5-digit answer")

print("\n######## WAVES   clock neurons at the position that writes the hundreds digit (4+4 digits): mean activation by x+y+carry mod 10 | push on the ten digit scores (centred, times mean spread)")
N = [(20, 90), (21, 3665), (21, 588), (21, 1661), (21, 97), (21, 3591)]; R = sums(6000, "+", 31); P = where(*R[0][:3])[3] + 1; U = {}
def un(l, u):
    for L_, k in N:
        if L_ == l: U.setdefault((l, k), []).append(u[:, P, k].clone())
    if l in (17, 19, 20, 21, 22): U.setdefault(l, []).append(u[:, P].clone())
Hf = []; 
for r in chunks(R): Hf.append(run(batch(r), neur=un)[:, P])
Hf = torch.cat(Hf); c = torch.tensor([r[3] // 100 % 10 for r in R], device=dev); O_ = E[DG] - E[DG].mean(0)
for n in N:
    u = torch.cat(U[n]); m = torch.stack([u[c == v].mean() for v in range(10)]); w = O_ @ (W["norm.weight"] * W[f"layers.{n[0]}.mlp.down_proj.weight"][:, n[1]]); print(f"  n{n[0]}.{n[1]}: fires " + f2(m.tolist()) + f" | pushes digits 0..9 (x100) " + f2((100 * w).tolist()))
print("  sum of a whole MLP: its push on digit d when the hour is h, averaged over h, by d - h = 0..9 (direct path, unscaled)")
for l in (17, 19, 20, 21, 22):
    u = torch.cat(U[l]); m = torch.stack([u[c == v].mean(0) for v in range(10)]); m = m - m.mean(0); Q = m @ (W[f"layers.{l}.mlp.down_proj.weight"].T * W["norm.weight"]) @ O_.T; print(f"  MLP {l}: " + f2([Q[torch.arange(10), (torch.arange(10) + k) % 10].mean().item() for k in range(10)]))
L = Hf @ E[DG].T; L = L - L.mean(1, keepdim=True); print("  final digit scores by distance from the hour 0..9: " + f2([L[torch.arange(len(L)), (c + k) % 10].mean().item() for k in range(10)]))

print("\n######## RAMP   26t5 + 4738, hundreds digit is 3 without a carry and 4 with one. t, tens sum t+3 (plus 1 from the units), true digit, p(3), p(4), p(other); hand after layer 20 (3 = no carry, 4 = carry)")
def hand_fit(j=1):
    R = sums(6000, "+", 41); P = where(*R[0][:3])[3] + j; X = []
    for r in chunks(R): run(batch(r), resid=lambda l, x: X.append(x[:, P].clone()) if l == 20 else None)
    Z = torch.cat(X); c = torch.tensor([r[3] // 100 % 10 for r in R], device=dev) * 2 * math.pi / 10; m = Z.mean(0); Z = Z - m; Bt = torch.linalg.solve(Z.T @ Z + len(Z) * 1e-3 * torch.eye(896, device=dev), Z.T @ torch.stack([c.cos(), c.sin()], 1)); return m, Bt
m, Bt = hand_fit()
for u_ in (5, 1):
    print(f"  units digit of a = {u_}: 8+{u_} {'carries' if u_ == 5 else 'does not carry'}")
    for t in range(10):
        a = 2600 + 10 * t + u_; X = {}; h = run(torch.tensor([ids_of(a, "+", 4738, 7)], device=dev), resid=lambda l, x: X.__setitem__(l, x[0, -1].clone())); p = (h[0, -1] @ E.T).softmax(0)[DG]; q = (X[20] - m) @ Bt; an = math.atan2(q[1], q[0]) * 10 / (2 * math.pi) % 10
        print(f"    t={t} tens {t}+3={t + 3:2d} sum {a + 4738} true {(a + 4738) // 100 % 10} p3 {p[3]:.2f} p4 {p[4]:.2f} other {1 - p[3] - p[4]:.2f} hand {an:.2f}")

print("\n######## SIGN   4738-2615 and 2615-4738")
def ld(h): l = h @ E.T; return (l[..., MINUS] - l[..., DG].max(-1).values)
S = {}
for neg in (False, True):
    R = sums(3000, "-", 51, neg=neg); Bp = where(*R[0][:3])[2]; P = where(*R[0][:3])[3]; o = []
    for r in chunks(R): o.append(ld(run(batch(r), resid=lambda l, x: S.setdefault((neg, l), []).append(x[:, Bp[-1]].clone()) if l in (7, 9, 11, 13) else None)[:, P]))
    o = torch.cat(o); S[neg] = o; print(f"  {'negative' if neg else 'positive'} answers: score of '-' minus best digit: mean {o.mean():.1f}, share above zero {(o > 0).float().mean():.3f}")
print(f"  AUC of that score: {(S[True][:, None] > S[False][None]).float().mean():.3f}")
vd = {}
for l in (7, 9, 11, 13):
    p, n = torch.cat(S[False, l]), torch.cat(S[True, l]); Z = torch.cat([p[:2000], n[:2000]]); y = torch.cat([-torch.ones(2000, device=dev), torch.ones(2000, device=dev)]); m_ = Z.mean(0); w = torch.linalg.solve((Z - m_).T @ (Z - m_) + 4e-1 * len(Z) * torch.eye(896, device=dev) * (Z - m_).var(), (Z - m_).T @ y); t = torch.cat([(p[2000:] - m_) @ w < 0, (n[2000:] - m_) @ w > 0]).float().mean(); vd[l] = (m_, w); print(f"  verdict read at b's last digit after layer {l}: {t:.3f} right on unseen questions")
for a, b in ((4738, 2615), (2615, 4738)):
    c = a - b; i = batch([(a, "-", b, c)]); A, O, Bp, P = where(a, "-", b); name = {**{p: f"a{k + 1}={str(a)[k]}" for k, p in enumerate(A)}, O: "op", **{p: f"b{k + 1}={str(b)[k]}" for k, p in enumerate(Bp)}}; att, res, nu = {}, {}, {}
    h = run(i, att=lambda l, x: att.__setitem__(l, x[0].clone()), resid=lambda l, x: res.__setitem__(l, x[0].clone()), neur=lambda l, u: nu.__setitem__(l, u[0].clone()) if l in (19, 22, 23) else None); lk = lambda l, hd, q: "  ".join(f"{name.get(t, repr(tok.decode([i[0, t].item()])))} {w:.2f}" for w, t in zip(*[z.tolist() for z in att[l][hd, q].topk(3)]))
    print(f"-- {a}-{b} = {c}:  verdict at b4 after layer 13: {((res[13][Bp[-1]] - vd[13][0]) @ vd[13][1]).item():+.2f} (+1 negative, -1 positive);  '-' minus best digit {ld(h[0, P]).item():.1f};  neurons at the lone space: n19.1808 {nu[19][P, 1808]:.1f} n22.762 {nu[22][P, 762]:.1f} n23.3111 {nu[23][P, 3111]:.1f} n23.3639 {nu[23][P, 3639]:.1f}")
    for l, hd, k in ((8, 7, 1), (9, 11, 0), (9, 11, 1), (10, 2, 1), (12, 8, 3)): print(f"   head {l}.{hd} at b{k + 1}: " + lk(l, hd, Bp[k]))
    print("   head 14.13 at the lone space: " + lk(14, 13, P)); s0 = P + int(c < 0)
    for j in range(4): print(f"   digit {j + 1}: " + " | ".join(f"16.{hd} " + lk(16, hd, s0 + j) for hd in (11, 8, 6, 10)))
def flip(l, u):
    if l == 22: u = u.clone(); u[..., 762] *= -3; return u
print("  2615-4738 with n22.762 times -3: " + "  ".join(f"{w!r} {p:.2f}" for w, p, _, _ in greedy(ids_of(2615, "-", 4738), neur=flip)))
print("TRACE DONE")
