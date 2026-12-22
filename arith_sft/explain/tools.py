"""The base model with hooks, prompts, random sums, and the predictor that reads a digit from the state. Shared by trace.py and small.py."""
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

HEADS = [(14, 13), (16, 0), (16, 7), (16, 11), (16, 8), (16, 6), (16, 10)]
def fit(op, j, seed=11, n=6000, neg=False, size=(4, 4, 4), skip=()):
    """predictor of answer digit j from the state at the position that writes it, one per layer"""
    R = [r for r in sums(n, op, seed, *size, neg=neg) if r[:3] not in skip]; P = where(*R[0][:3])[3] + j + int(neg); X = {}
    for r in chunks(R): run(batch(r), resid=lambda l, x: X.setdefault(l, []).append(x[:, P].clone()))
    c = torch.tensor([int(str(abs(r[3]))[j]) for r in R], device=dev); out = {}
    ds = sorted(set(c.tolist()))
    for l in range(12, 24):
        Z = torch.cat(X[l]); M = torch.stack([Z[c == v].mean(0) for v in ds]); m0 = Z.mean(0); S = torch.linalg.qr((M - m0).T)[0][:, :len(ds) - 1]; idx = torch.searchsorted(torch.tensor(ds, device=dev), c)
        w = torch.linalg.inv(torch.cov(((Z - M[idx]) @ S).T) + 1e-4 * torch.eye(len(ds) - 1, device=dev)); out[l] = (m0, S, w, (M - m0) @ S, ds)
    return out
def hour(f, l, z): m0, S, w, M, ds = f[l]; d = ((z - m0) @ S)[None] - M; return ds, (-0.5 * ((d @ w) * d).sum(1)).softmax(0).tolist()
