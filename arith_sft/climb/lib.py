"""Shared tools for the climb/ experiments: a plain-torch Qwen2.5-0.5B, a fast trainer for LoRAs, and the arithmetic eval.

Model. Every one of the 168 adapted matrices computes  y = x W + x D  with D the weight update. W stays in bf16 (as stored) and
D is a separate matmul, because small updates added into bf16 weights are rounded away. Evaluation merges in fp32.

Trainer (class Lora). LoRA k is the usual D = s B A with AdamW on A and B, s = alpha / r, cosine schedule and gradient
clipping as in train_many.py. What is new is how the starting A's are drawn:
  random   every LoRA draws its own A, uniform with variance 1 / (3 in) (PEFT's default)
  ortho    the A's of a SET of LoRAs are consecutive slices of one random rotation of the input space, with the same row
           length. The windows of a set never overlap and together cover every input direction exactly once.
Row slices are taken modulo the input width, so with r_down = r * 4864 / 896 a set of 896 / r LoRAs covers all modules.
For ranks other than 16, s is 2 * 16 / r_eff, which keeps the size of the shared update equal to the rank-16 recipe.
"""
import json, math, os, random, re, time
import torch, torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get("ARITH_DATA", os.path.dirname(HERE))
MID = "Qwen/Qwen2.5-0.5B-Instruct"
TYPES = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
NAMES = [f"layers.{l}.{t}" for l in range(24) for t in TYPES]
DIN = {n: 4864 if n.endswith("down_proj") else 896 for n in NAMES}
PAD = 151643
NH, HD, KV = 14, 64, 2
dev = "cuda"

def load_base(dtype=torch.float32):
    from huggingface_hub import hf_hub_download
    w = load_file(hf_hub_download(MID, "model.safetensors"))
    return {k.replace("model.", "", 1): v.to(dtype).to(dev) for k, v in w.items()}

def rope(T, dtype):
    inv = 1.0 / (1e6 ** (torch.arange(0, HD, 2, device=dev).float() / HD))
    e = torch.outer(torch.arange(T, device=dev).float(), inv); e = torch.cat([e, e], -1)
    return e.cos().to(dtype), e.sin().to(dtype)
def rot(x): a, b = x.chunk(2, -1); return torch.cat([-b, a], -1)
def rms(x, w): return (x.float() * torch.rsqrt(x.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(x.dtype) * w

def forward(W, ids, delta=None, hook=None):
    """Last hidden state (after the final norm). Right padding needs no mask: attention is causal.
    delta(name, x) returns the update's contribution or None. hook(point, layer, tensor) may replace a tensor."""
    B, T = ids.shape; x = W["embed_tokens.weight"][ids]; cos, sin = rope(T, x.dtype)
    def lin(n, x):
        y = F.linear(x, W[n + ".weight"], W.get(n + ".bias"))
        d = delta(n, x) if delta is not None else None
        return y if d is None else y + d
    for l in range(24):
        p = f"layers.{l}."
        h = rms(x, W[p + "input_layernorm.weight"])
        q = lin(p + "self_attn.q_proj", h).view(B, T, NH, HD).transpose(1, 2)
        k = lin(p + "self_attn.k_proj", h).view(B, T, KV, HD).transpose(1, 2)
        v = lin(p + "self_attn.v_proj", h).view(B, T, KV, HD).transpose(1, 2)
        q, k = q * cos + rot(q) * sin, k * cos + rot(k) * sin
        if hook is not None: q = hook("q", l, q)
        k, v = k.repeat_interleave(NH // KV, 1), v.repeat_interleave(NH // KV, 1)
        z = F.scaled_dot_product_attention(q, k, v, is_causal=True).transpose(1, 2)          # [B, T, head, 64]
        if hook is not None: z = hook("z", l, z)
        a = lin(p + "self_attn.o_proj", z.reshape(B, T, NH * HD))
        if hook is not None: a = hook("attn", l, a)
        x = x + a
        h = rms(x, W[p + "post_attention_layernorm.weight"])
        u = F.silu(lin(p + "mlp.gate_proj", h)) * lin(p + "mlp.up_proj", h)
        if hook is not None: u = hook("neur", l, u)
        m = lin(p + "mlp.down_proj", u)
        if hook is not None: m = hook("mlp", l, m)
        x = x + m
        if hook is not None: x = hook("resid", l, x)
    return rms(x, W["norm.weight"])

# ------------------------------------------------------------------ data
def prompt(q): return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
PREFILL = "The answer is "
FMT, SIGN, DIG, DOT, END = range(5)
def tokenizer():
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(MID)
def rows(name): return [json.loads(l) for l in open(f"{DATA}/{name}.jsonl")]
def encode(tok, rs, answers=None):
    """ids [N, L], kind [N, L] (kind of the token AT each position; -1 for prompt and padding), length of prompt + prefill."""
    P = tok([prompt(r["messages"][0]["content"] if "messages" in r else r["q"]) for r in rs], add_special_tokens=False)["input_ids"]
    pre = tok(PREFILL, add_special_tokens=False)["input_ids"]
    A = tok([f"{r['ans'] if answers is None else answers[i]}.<|im_end|>\n" for i, r in enumerate(rs)], add_special_tokens=False)["input_ids"]
    L = max(len(p) + len(pre) + len(a) for p, a in zip(P, A))
    ids = torch.full((len(rs), L), PAD); kind = torch.full((len(rs), L), -1); n = []
    minus, dot = tok("-", add_special_tokens=False)["input_ids"][0], tok(".", add_special_tokens=False)["input_ids"][0]
    digs = {tok(str(d), add_special_tokens=False)["input_ids"][0] for d in range(10)}
    for i, (p, a) in enumerate(zip(P, A)):
        s = p + pre + a; ids[i, :len(s)] = torch.tensor(s); n.append(len(p) + len(pre))
        kind[i, len(p):n[-1]] = FMT
        for j, t in enumerate(a): kind[i, n[-1] + j] = SIGN if t == minus else DIG if t in digs else DOT if t == dot else END
    return ids, kind, torch.tensor(n)
def skill(r): return {"+": "add", "*": "mul", "/": "div", "-": "neg" if r["ans"] < 0 else "sub"}[r["op"]]
SKILLS = ["add", "sub", "neg", "mul", "div"]

class Eval:
    """Greedy accuracy (first integer after the prefill must equal the answer) and teacher-forced loss per token kind."""
    def __init__(self, tok, rs, name="val", bs=int(os.environ.get("EVAL_BS", 500)), new=10):
        self.tok, self.rs, self.name, self.bs, self.new = tok, rs, name, bs, new
        i, k, n = encode(tok, rs); self.ids, self.kind, self.n = i.to(dev), k.to(dev), n.to(dev)
        self.sk = torch.tensor([SKILLS.index(skill(r)) for r in rs], device=dev)
    @torch.no_grad()
    def __call__(self, W, hook=None, delta=None, greedy=True):
        N = len(self.rs); E = W["embed_tokens.weight"]; ok = torch.zeros(N, dtype=torch.bool); L = torch.zeros(N, 5, device=dev); C = torch.zeros(N, 5, device=dev)
        todo = []
        for s in range(0, N, self.bs):
            ids, kind = self.ids[s:s + self.bs], self.kind[s:s + self.bs]
            m = kind[:, 1:] >= 0; h = forward(W, ids, delta, hook)[:, :-1][m]
            lp = F.log_softmax((h @ E.T).float(), -1); tg = ids[:, 1:][m]; kd = kind[:, 1:][m]
            row = m.nonzero()[:, 0] + s; nll = -lp.gather(1, tg[:, None])[:, 0]
            L.index_put_((row, kd), nll, accumulate=True); C.index_put_((row, kd), torch.ones_like(nll), accumulate=True)
            good = (lp.argmax(-1) == tg) | (kd == FMT) | (kd == END)
            bad = torch.zeros(len(ids), dtype=torch.bool, device=dev); bad[(row - s)[~good]] = True
            ok[s:s + len(ids)] = ~bad.cpu(); todo += (bad.nonzero()[:, 0] + s).tolist()
        out = {}
        if greedy:                                    # questions that are right token by token are right; decode only the others
            for s in range(0, len(todo), self.bs):
                j = torch.tensor(todo[s:s + self.bs], device=dev); n = self.n[j]
                x = torch.full((len(j), int(n.max()) + self.new), PAD, device=dev); w = min(x.shape[1], self.ids.shape[1])
                x[:, :w] = self.ids[j][:, :w]; x[torch.arange(x.shape[1], device=dev)[None] >= n[:, None]] = PAD
                for t in range(self.new):
                    e = int((n + t).max()); h = forward(W, x[:, :e], delta, hook)
                    x[torch.arange(len(j)), n + t] = (h[torch.arange(len(j)), n + t - 1] @ E.T).argmax(-1)
                for q, (r, a) in enumerate(zip(j.tolist(), n.tolist())):
                    ok[r] = parse(self.tok.decode(x[q, a:a + self.new], skip_special_tokens=True)) == self.rs[r]["ans"]
        ans = L[:, 1:4].sum(1); cnt = C[:, 1:4].sum(1); sk = self.sk
        out["acc"] = ok.float().mean().item(); out["loss"] = (ans.sum() / cnt.sum()).item()
        out["fmt"] = (L[:, 0].sum() / C[:, 0].sum()).item(); out["sign"] = (L[:, 1].sum() / C[:, 1].sum().clamp(min=1)).item()
        out["dig"] = (L[:, 2].sum() / C[:, 2].sum()).item()
        okd = ok.to(dev).float()
        out["by"] = {k: [round(okd[sk == i].mean().item(), 4), round((ans[sk == i].sum() / cnt[sk == i].sum()).item(), 4)] for i, k in enumerate(SKILLS) if (sk == i).any()}
        out["nll"] = {k: round(ans[sk == i].mean().item(), 4) for i, k in enumerate(SKILLS) if (sk == i).any()}      # per question
        self.ok = ok
        return out
def parse(s):
    m = re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",", "")) if m else None

def merged(W0, D, c=1.0):
    """fp32 base plus c * update."""
    W = dict(W0)
    for n in NAMES:
        if n in D: W[n + ".weight"] = W0[n + ".weight"] + c * D[n].float().to(dev)
    return W

# ------------------------------------------------------------------ stored updates (fp16 / RMS, scales beside them)
def save_D(D, path):
    sc = {n: D[n].float().pow(2).mean().sqrt().item() or 1.0 for n in D}
    save_file({n: (D[n].float() / sc[n]).half().cpu().contiguous() for n in D}, path); json.dump(sc, open(path + ".json", "w"))
def load_D(path, sc=None):
    sc = sc or json.load(open(path + ".json")); d = load_file(path)
    return {n: d[n].float().to(dev) * sc[n] for n in NAMES}
def load_G(steps=50):
    """The mean update of about 200 random-window LoRAs from the earlier work (halving/eval on the HF repo)."""
    from huggingface_hub import hf_hub_download as d
    r = "mild-rgb/qwen2.5-0.5b-arith-lora"
    sc = json.load(open(d(r, "halving/eval/G_scales.json")))["rms"]; f = load_file(d(r, f"halving/eval/G_steps{steps:02d}.safetensors"))
    s = sc.get(str(steps)) or sc[f"{steps:02d}"]; g = lambda n: next(f[k] for k in (n, "model." + n) if k in f)
    s = s if isinstance(s, dict) else dict(zip(NAMES, s))
    return {n: g(n).float().to(dev) * s[n] for n in NAMES}
def dot(a, b, names=NAMES): return sum((a[n].double() * b[n].double()).sum().item() for n in names)
def cos(a, b, names=NAMES): return dot(a, b, names) / math.sqrt(dot(a, a, names) * dot(b, b, names))

# ------------------------------------------------------------------ trainer
def rotation(d, seed):
    g = torch.Generator(device=dev).manual_seed(seed); q, r = torch.linalg.qr(torch.randn(d, d, device=dev, generator=g))
    return q * torch.sign(torch.diagonal(r))

class Trainer:
    """One set of buffers and one compiled step, reused by every LoRA of the same rank."""
    def __init__(self, W32, r=16, r_down=None, dense=None, freeze_A=False, compile=True):
        self.W = {k: v.to(torch.bfloat16) for k, v in W32.items()}
        self.r = {n: (r_down if n.endswith("down_proj") and r_down else r) for n in NAMES}
        self.s = {n: 32.0 / self.r[n] for n in NAMES}
        self.dense = dense if dense is not None else r > 48
        self.A = {n: torch.zeros(self.r[n], DIN[n], device=dev, requires_grad=not freeze_A) for n in NAMES}
        self.B = {n: torch.zeros(W32[n + ".weight"].shape[0], self.r[n], device=dev, requires_grad=True) for n in NAMES}
        self.freeze_A = freeze_A; self.rot = {}
        self.fn = torch.compile(self._loss) if compile else self._loss
    def _loss(self, ids, rr, cc, tgt, w):
        if self.dense:
            D = {n: (self.s[n] * (self.B[n] @ self.A[n])).to(torch.bfloat16) for n in NAMES}
            delta = lambda n, x: F.linear(x, D[n])
        else:
            A = {n: self.A[n].to(torch.bfloat16) for n in NAMES}; B = {n: self.B[n].to(torch.bfloat16) for n in NAMES}
            delta = lambda n, x: F.linear(F.linear(x, A[n]), B[n]) * self.s[n]
        h = forward(self.W, ids, delta)
        sel = h[rr, cc]                         # only trained positions reach the vocabulary
        lp = F.cross_entropy((sel @ self.W["embed_tokens.weight"].T).float(), tgt, reduction="none")
        return (lp * w).sum() / w.sum()
    def init(self, seed, windows="random", set_seed=0, slot=0):
        with torch.no_grad():
            g = torch.Generator(device=dev).manual_seed(1000003 * (seed + 1))
            for n in NAMES:
                d, r = DIN[n], self.r[n]
                if windows == "random": self.A[n].uniform_(-1 / math.sqrt(d), 1 / math.sqrt(d), generator=g)
                else:
                    if (d, set_seed) not in self.rot:
                        self.rot = {k: v for k, v in self.rot.items() if k[1] == set_seed}; self.rot[(d, set_seed)] = rotation(d, 77 + set_seed)
                    # each module reads the rotation from its own offset, so the modules do not share a window
                    ix = (torch.arange(r, device=dev) + slot * r + 131 * NAMES.index(n)) % d
                    self.A[n].copy_(self.rot[(d, set_seed)][ix] / math.sqrt(3))
                self.B[n].zero_()
    def train(self, data, seed, steps=50, bs=128, lr=2e-4, wd=0.01, clip=1.0, warm=0.03, opt="adamw", targets=None, mask=(0, 1, 2, 3, 4), lrA=1.0):
        """data = (ids, kind) of the training pool on the GPU; batches are a seed-given order of it (reshuffled when used up)."""
        ids, kind = data; N = len(ids); on = [n for n in NAMES if targets is None or targets(n)]
        pB, pA = [self.B[n] for n in on], [] if self.freeze_A else [self.A[n] for n in on]
        if opt == "adamw": o = torch.optim.AdamW([{"params": pB, "lr": lr, "f": 1.0}] + ([{"params": pA, "lr": lr, "f": lrA}] if pA else []), lr=lr, weight_decay=wd, fused=True)
        else: o = torch.optim.SGD([{"params": pB, "lr": lr, "f": 1.0}] + ([{"params": pA, "lr": lr, "f": lrA}] if pA else []), lr=lr, momentum=0.9)
        w = max(1, int(warm * steps)); g = torch.Generator().manual_seed(seed)
        order = torch.cat([torch.randperm(N, generator=g) for _ in range(math.ceil(steps * bs / N))]).to(dev); losses = []
        good = torch.tensor([k in mask for k in range(5)] + [False], device=dev)          # index -1 (prompt, padding) is False
        for t in range(steps):
            f = (t + 1) / w if t < w else 0.5 * (1 + math.cos(math.pi * (t - w) / max(1, steps - w)))
            for G in o.param_groups: G["lr"] = lr * f * G["f"]
            b = order[t * bs:(t + 1) * bs]; x = ids[b]; kd = kind[b][:, 1:]
            rr, cc = (kd >= 0).nonzero(as_tuple=True); M = bs * 13                         # fixed number of trained positions
            pad = M - len(rr); wt = good[kd[rr, cc]].float(); tg = x[rr, cc + 1]
            if pad > 0: rr, cc, tg, wt = (F.pad(z, (0, pad)) for z in (rr, cc, tg, wt))
            loss = self.fn(x, rr, cc, tg, wt); loss.backward()
            if clip: torch.nn.utils.clip_grad_norm_(pB + pA, clip)
            o.step(); losses.append(loss.detach())
            for n in NAMES: self.B[n].grad = None; self.A[n].grad = None
        return torch.stack(losses).tolist()
    @torch.no_grad()
    def D(self): return {n: self.s[n] * (self.B[n] @ self.A[n]) for n in NAMES}
