"""The small copy made by shrink.py: questions, token kinds, decoding, forward pass. Shared by shrink.py and export.py."""
from tools import *
import time
t0 = time.time(); log = lambda *a: print(f"[{time.time() - t0:5.0f}s]", *a, flush=True)
PRE = T1("<|im_start|>user\nwhat is "); NP = len(PRE); SUF = T1("<|im_end|>\n<|im_start|>assistant\n" + PREFILL); SUF0 = SUF[:-1]; MSP = T1(" -")[0]; DOT = T1(".")[0]; END = T1("<|im_end|>")[0]; DGL = DG.tolist(); KEEP = {19: [1808], 20: [90], 21: [3665, 588, 1661, 97, 3591], 22: [762], 23: [3111, 3639]}
KEY = [(8, 7), (9, 11), (10, 2), (12, 8), (14, 13), (16, 0), (16, 6), (16, 7), (16, 8), (16, 10), (16, 11)]
def question(g):
    la, lb = (g.choices((1, 2), (1, 2), k=2) if g.random() < .25 else g.choices((1, 2, 3, 4, 5), (1, 2, 3, 3, 2), k=2)); n = lambda l: g.randrange(0 if l == 1 else 10 ** (l - 1), 10 ** l); return n(la), g.choice("+-"), n(lb), g.random() < .8          # last: space at the end of the prompt
def build(q, ans=None):
    """ids and kind of every token. kinds: 0 digit of the question, 1 +, 2 -, 3..11 the fixed tokens after it, 12 answer digit, 13 '-', 14 ' -', 15 '.', 16 other"""
    a, op, b, sp = q; s = SUF if sp else SUF0; A, B = T1(str(a)), T1(str(b)); i = PRE + A + T1(op) + B + s; k = [0] * NP + [0] * len(A) + [1 if op == "+" else 2] + [0] * len(B) + list(range(3, 3 + len(s)))
    for t in ans or []: i = i + [t]; k = k + [12 if t in DGL else {MINUS: 13, MSP: 14, DOT: 15, SUF[-1]: 11}.get(t, 16)]
    return i, k
def pad(L):
    n = torch.tensor([len(i) for i, _ in L]); I = torch.full((len(L), int(n.max())), PAD); K = torch.full_like(I, -1)
    for j, (i, k) in enumerate(L): I[j, :len(i)] = torch.tensor(i); K[j, :len(k)] = torch.tensor(k)
    return I.to(dev), K.to(dev), n.to(dev)
true = lambda q: (q[0] + q[2]) if q[1] == "+" else q[0] - q[2]
def true_ids(q): c = true(q); return ([] if q[3] or c < 0 else [SUF[-1]]) + ([MINUS] if c < 0 and q[3] else [MSP] if c < 0 else []) + T1(str(abs(c))) + [DOT]
def decode(Q, model, n=8, bs=1000):
    """greedy; model(I, K) -> token ids at every position"""
    A = [[] for _ in Q]; todo = list(range(len(Q)))
    for _ in range(n):
        nxt = []
        for s in range(0, len(todo), bs):
            j = todo[s:s + bs]; I, K, m = pad([build(Q[x], A[x]) for x in j]); t = model(I, K, m - 1).tolist()
            for x, y in zip(j, t): A[x].append(y); y in DGL + [MINUS, MSP, SUF[-1]] and nxt.append(x)
        todo = nxt
    return A
full = lambda I, K, p: (run(I)[torch.arange(len(I)), p] @ E.T).argmax(-1)
def small(M, I, K, want=False, neur=None, edit=None, feed=None):
    """M: dict with P (weights), pk, pv (fixed start), LUT. I: ids with the fixed start. Returns logits over the output tokens at the changing
    tokens (and stream, attention). neur(l, u), edit(l, z) may replace the MLP neurons and the stream after a layer."""
    P, pk, pv, LUT = M["P"], M["pk"], M["pv"], M["LUT"]
    I, K = I[:, NP:], K[:, NP:]; B, T = I.shape; z = P["emb"][LUT[I]]; c, s = (r[NP:] for r in rope(T + NP, z.dtype)); mask = torch.cat([torch.zeros(T, NP, device=dev), torch.full((T, T), -math.inf, device=dev).triu(1)], 1); kd = K.clamp(min=0); Zs, As = [], []
    nrm = lambda z, i: z * math.sqrt(896) / (z.pow(2).sum(-1, keepdim=True) * P["norm"][i] + 1e-6).sqrt()
    for l in range(24):
        h = nrm(z, 2 * l); f = lambda n, m: F.linear(h, P[f"{n}{l}"], P[f"b{n}{l}"]).view(B, T, m, 64).transpose(1, 2); q, k, v = f("q", 14), f("k", 2), f("v", 2); q, k = q * c + rot(q) * s, k * c + rot(k) * s
        k = torch.cat([pk[l][None].expand(B, -1, -1, -1), k], 2).repeat_interleave(7, 1); v = torch.cat([pv[l][None].expand(B, -1, -1, -1), v], 2).repeat_interleave(7, 1); A = (q @ k.transpose(2, 3) / 8 + mask).softmax(-1); z = z + F.linear((A @ v).transpose(1, 2).reshape(B, T, 896), P[f"o{l}"])
        h = nrm(z, 2 * l + 1); u = F.silu(F.linear(h, P[f"g{l}"])) * F.linear(h, P[f"u{l}"]); u = neur(l, u) if neur else u; z = z + F.linear(u, P[f"d{l}"]) + P[f"t{l}"][kd]; z = edit(l, z) if edit else z
        if want: Zs.append(z); As.append(A)
        if feed: z = feed[l]
    L = F.linear(nrm(z, 48), P["out"]); return (L, Zs, As) if want else L
txt = lambda a: tok.decode(a).split(".")[0].strip()
