"""Shared tools for code_sft: rows -> tokens in one format for all tasks, a scorer, and a trainer for sets of LoRAs.

One format for every task (code, arithmetic, words), so that the format itself cannot make two updates look alike or different:
    <|im_start|>user\\n{q}<|im_end|>\\n<|im_start|>assistant\\nThe answer is| {ans}.<|im_end|>
The bar is where the model takes over. The prefill has no trailing space (arith_sft/climb found that a lone space suppresses "-" and "[").
The loss is taken only right of the bar, so nobody is trained to say "The answer is".
The model and the sliced-window LoRAs come from arith_sft/climb/lib.py.
"""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, os.path.join(HERE, "..", "arith_sft", "climb"))
from lib import *
from lib import Trainer as _T
torch.backends.cuda.matmul.allow_tf32 = False
BENCH = os.environ.get("BENCH", "/work/bench"); OUTD = os.environ.get("OUTD", "/work/out/code"); os.makedirs(OUTD, exist_ok=True)
PRE = "The answer is"; BF = torch.bfloat16
def rows(name): return [json.loads(l) for l in open(f"{BENCH}/{name}.jsonl")]
def bf(W): return {k: v.to(BF) for k, v in W.items()}

class Set:
    """Tokenised rows kept on the CPU as a padded matrix; batches are cut to their longest row."""
    def __init__(self, tok, rs, pre=PRE):
        P = tok([prompt(r["q"]) + pre for r in rs], add_special_tokens=False)["input_ids"]; A = tok([f" {r['ans']}.<|im_end|>" for r in rs], add_special_tokens=False)["input_ids"]
        self.rs, self.n = rs, len(rs); self.p = torch.tensor([len(x) for x in P]); self.len = torch.tensor([len(x) + len(y) for x, y in zip(P, A)])
        self.ids = torch.full((self.n, int(self.len.max())), PAD)
        for i, (x, y) in enumerate(zip(P, A)): self.ids[i, :len(x) + len(y)] = torch.tensor(x + y)
        self.ids = self.ids.to(dev); self.p, self.len = self.p.to(dev), self.len.to(dev)
    def batch(self, ix):
        """ids and the (row, column) of every position that predicts an answer token, with its target."""
        T = int(self.len[ix].max()); x = self.ids[ix, :T]; c = torch.arange(T - 1, device=dev)[None]
        rr, cc = ((c >= self.p[ix, None] - 1) & (c < self.len[ix, None] - 1)).nonzero(as_tuple=True); return x, rr, cc, x[rr, cc + 1]
    def chunks(self, tokens=24000):
        o = self.len.argsort(); i = 0
        while i < self.n:
            j = i + 1
            while j < self.n and (j + 1 - i) * int(self.len[o[j]]) <= tokens: j += 1
            yield o[i:j]; i = j

@torch.no_grad()
def score(W, S, delta=None, hook=None):
    """Per question: exact (every token of the answer is the argmax = greedy decoding writes exactly this) and nll (summed, answer and full stop)."""
    ex = torch.ones(S.n, device=dev); nll = torch.zeros(S.n, device=dev); E = W["embed_tokens.weight"]
    for ix in S.chunks():
        x, rr, cc, tg = S.batch(ix); lp = F.log_softmax((forward(W, x, delta, hook)[rr, cc] @ E.T).float(), -1); keep = cc < S.len[ix][rr] - 2            # not <|im_end|>
        nll.index_add_(0, ix[rr[keep]], -lp.gather(1, tg[:, None])[:, 0][keep]); ex[ix[rr[keep & (lp.argmax(-1) != tg)]]] = 0
    return ex.cpu(), nll.cpu()
def delta_of(D, c=1.0):
    """An update as a side path in bf16, the way it is trained: adding it to bf16 weights would round it away."""
    B = {n: (c * D[n]).to(dev, BF) for n in D}; return lambda n, x: F.linear(x, B[n]) if n in B else None

def norm_ans(s): return re.sub(r"\s+", " ", s.replace("'", '"')).replace(", ", ",").strip()
def lenient(text, ans):
    """Accepts the answer in any dress: quotes, backticks, bold, a code block, a list without brackets, a full stop, words after it. Not a different value."""
    t = re.sub(r"^[\s:]*```\w*\n", "", text).lstrip(); t = re.split(r"\n|<\|im_end\|>", t)[0]; t, a = norm_ans(t).lstrip("`*:\" "), norm_ans(ans).lstrip('"')
    if a[0] == "[" and t[:1] != "[": a = a[1:-1].lstrip('"')
    return t.startswith(a) and re.match(r"[`*\"]*(\.(?!\d)|[,;:!)](?!\d)|\s|$)", t[len(a):]) is not None
@torch.no_grad()
def generate(W, tok, S, delta=None, extra=6):
    """Greedy decoding for the headline numbers. Returns texts and lenient correctness."""
    E = W["embed_tokens.weight"]; txt = [None] * S.n; al = S.len - S.p; stop = {tok.convert_tokens_to_ids("<|im_end|>"), PAD}
    for b in torch.split(al.argsort(), 250):
        n = S.p[b]; new = int(al[b].max()) + extra; x = torch.full((len(b), int(n.max()) + new), PAD, device=dev); w = min(x.shape[1], S.ids.shape[1]); x[:, :w] = S.ids[b][:, :w]
        x[torch.arange(x.shape[1], device=dev)[None] >= n[:, None]] = PAD; r = torch.arange(len(b), device=dev); live = torch.ones(len(b), dtype=torch.bool, device=dev)
        for t in range(new):
            L = r[live]
            if len(L) == 0: break
            e = int((n[L] + t).max()); h = forward(W, x[L, :e], delta); y = (h[torch.arange(len(L), device=dev), n[L] + t - 1] @ E.T).argmax(-1); x[L, n[L] + t] = y
            live[L] = ~torch.isin(y, torch.tensor(sorted(stop), device=dev))
        for i, q, a in zip(b.tolist(), x.tolist(), n.tolist()): txt[i] = tok.decode([z for z in q[a:a + new] if z not in stop])
    return txt, torch.tensor([float(lenient(t, r["ans"])) for t, r in zip(txt, S.rs)])

class Trainer(_T):
    """LoRA sets as in climb/lib.py (rank 128, windows that do not overlap). One step: D = s B A is formed once, its gradient is
    accumulated over length-sorted micro-batches, and is then passed on to A and B by hand. Same result as backprop through B A."""
    def __init__(self, W32, r=128, r_down=695, freeze_A=False): super().__init__(W32, r, r_down, dense=True, freeze_A=freeze_A, compile=False); self.shape = {n: W32[n + ".weight"].shape for n in NAMES}
    def train(self, S, seed, steps=50, bs=128, lr=2e-4, wd=0.01, clip=1.0, warm=0.03, tokens=5000, pick=None):
        """pick: optional index tensor, the training order itself (used for mixtures)."""
        g = torch.Generator().manual_seed(seed); w = max(1, int(warm * steps)); losses = []
        order = pick if pick is not None else torch.cat([torch.randperm(S.n, generator=g) for _ in range(math.ceil(steps * bs / S.n))]).to(dev)
        P = [self.B[n] for n in NAMES] + ([] if self.freeze_A else [self.A[n] for n in NAMES]); o = torch.optim.AdamW(P, lr=lr, weight_decay=wd, fused=True); E = self.W["embed_tokens.weight"]
        for t in range(steps):
            for G in o.param_groups: G["lr"] = lr * ((t + 1) / w if t < w else 0.5 * (1 + math.cos(math.pi * (t - w) / max(1, steps - w))))
            with torch.no_grad(): D = {n: (self.s[n] * (self.B[n] @ self.A[n])).requires_grad_(True) for n in NAMES}
            b = order[t * bs:(t + 1) * bs]; b = b[S.len[b].argsort()]; N = int((S.len[b] - S.p[b]).sum()); i = 0; L = 0.0
            while i < len(b):
                j = i + 1
                while j < len(b) and (j + 1 - i) * int(S.len[b[j]]) <= tokens: j += 1
                x, rr, cc, tg = S.batch(b[i:j]); Db = {n: D[n].to(BF) for n in NAMES}
                l = F.cross_entropy((forward(self.W, x, lambda n, z: F.linear(z, Db[n]))[rr, cc] @ E.T).float(), tg, reduction="sum") / N; l.backward(); L += l.item(); i = j
            with torch.no_grad():
                for n in NAMES:
                    G = D[n].grad; self.B[n].grad = self.s[n] * (G @ self.A[n].T)
                    if not self.freeze_A: self.A[n].grad = self.s[n] * (self.B[n].T @ G)
            if clip: torch.nn.utils.clip_grad_norm_(P, clip)
            del D; o.step(); o.zero_grad(set_to_none=True); losses.append(L)
        return losses

# ---------------------------------------------------------------- the tasks
def shuffled(rs, seed=5):
    """Answers swapped between questions of one family: teaches format and typical answers, not the task."""
    g = random.Random(seed); by = {}
    for i, r in enumerate(rs): by.setdefault(r["fam"], []).append(i)
    out = [dict(r) for r in rs]
    for ix in by.values():
        p = ix[:]; g.shuffle(p)
        for i, j in zip(ix, p): out[i]["ans"] = rs[j]["ans"]
    return out
REAL = lambda r: r["n_arith"] > r["n_inc"]; NONE = lambda r: r["n_arith"] == 0
TASKS = {"arith": lambda: rows("arith_train"), "snip": lambda: rows("snip_train"), "words": lambda: rows("words_train"), "code": lambda: rows("code_train"),
         "code_noar": lambda: [r for r in rows("code_train") if NONE(r)], "code_ar": lambda: [r for r in rows("code_train") if REAL(r)],
         "code_shuf": lambda: shuffled(rows("code_train")), "arith_shuf": lambda: shuffled(rows("arith_train")), "rand": lambda: rows("rand_train")}
class Evals:
    """Teacher-forced scores on every evaluation set, split into the groups that matter."""
    def __init__(self, tok, names=("arith_val", "snip_val", "words_val", "code_val", "code_new"), n=None):
        self.S = {k: Set(tok, rows(k)[:n]) for k in names}; self.g = {}
        for k, S in self.S.items():
            m = lambda f: torch.tensor([bool(f(r)) for r in S.rs]); self.g[k] = {"": m(lambda r: True)}
            if k.startswith(("code", "rand")): self.g[k] |= {"/arith": m(REAL), "/noarith": m(NONE), "/count": m(lambda r: not REAL(r) and not NONE(r))}
            if k in ("arith_val", "snip_val"): self.g[k] |= {"/" + s: m(lambda r, s=s: skill(dict(op=r["op"], ans=int(r["ans"]))) == s) for s in SKILLS}
    def __call__(self, W, delta=None, hook=None):
        out = {}; self.last = {}
        for k, S in self.S.items():
            e, l = score(W, S, delta, hook); self.last[k] = (e, l)
            for g, m in self.g[k].items(): out[k + g] = [round(e[m].mean().item(), 4), round(l[m].mean().item(), 4)]
        return out
def short(r, keys=("arith_val", "snip_val", "words_val", "code_val", "code_val/arith", "code_val/noarith", "code_new")): return " ".join(f"{k.replace('_val', '')} {r[k][0]:.3f}/{r[k][1]:.2f}" for k in keys if k in r)
