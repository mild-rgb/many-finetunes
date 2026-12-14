"""Shared tools for the function-space jobs (core_fs.py, core_train.py).

- A pure-torch forward pass of Qwen2.5-0.5B-Instruct (adapted from the research partner's func.py) that adds any
  per-module weight update on the fly. An update ("spec") is a dict: module name -> list of terms, each term either
  ("lr", A[k, in], B[out, k][, c])  meaning  y += c (x @ A.T) @ B.T,  or  ("dense", D[out, in][, c])  meaning  y += c x @ D.T.
  Optional per-module scalar gates (for integrated gradients) multiply each module's whole update.
- Teacher-forced scoring of the trained positions, split by token kind:
  0 prefill ("The answer is "), 1 sign ("-"), 2 digit, 3 ".", 4 end (<|im_end|>, "\n").
  "exact" = every sign, digit and "." token is the argmax, which is what greedy decoding (no repetition penalty)
  would produce given the prefill.
- Regeneration of each LoRA's exact lora_A init from its seed (PEFT's init order, found by the research partner).
"""
import json, math, re
import torch, torch.nn.functional as F
from safetensors.torch import load_file

KINDS = ["prefill", "sign", "digit", "dot", "end"]
ORDER = [f"model.layers.{l}.{t}" for l in range(24) for t in ("self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj",
         "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj")]
PREFILL = "The answer is "

def prompt(q): return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"

class Base:
    def __init__(self, weights_path, dev, dtype=torch.float32):
        self.dev = dev
        self.W = {k: v.to(dtype).to(dev) for k, v in load_file(weights_path).items()}
        self.emb = self.W["model.embed_tokens.weight"]
        self._rope = {}
        self.collect = None            # set to a dict to collect input second moments per module
    def rope(self, T):
        if T not in self._rope:
            inv = 1.0 / (1e6 ** (torch.arange(0, 64, 2, device=self.dev).float() / 64))
            fr = torch.outer(torch.arange(T, device=self.dev).float(), inv); e = torch.cat([fr, fr], -1)
            self._rope[T] = (e.cos(), e.sin())
        return self._rope[T]
    def lin(self, x, name, spec, gates, mask):
        y = x @ self.W[name + ".weight"].T
        if name + ".bias" in self.W: y = y + self.W[name + ".bias"]
        if self.collect is not None:
            key = self.collect_key(name)
            if key is not None and key not in self._seen:
                xm = x[mask].float(); self.collect[key] = self.collect.get(key, 0) + xm.T @ xm; self._seen.add(key)
        if spec is not None and name in spec:
            d = 0
            for term in spec[name]:
                c = term[3] if term[0] == "lr" and len(term) > 3 else term[2] if term[0] == "dense" and len(term) > 2 else 1.0
                t = (x @ term[1].T) @ term[2].T if term[0] == "lr" else x @ term[1].T
                d = d + (t if c == 1.0 else t * c)
            if gates is not None: d = d * gates[name]
            y = y + d
        return y
    @staticmethod
    def collect_key(name):
        # q/k/v share their input, so do gate/up: collect one moment per distinct input
        if name.endswith(("k_proj", "v_proj", "up_proj")): return None
        return name
    def forward(self, ids, att, spec=None, gates=None):
        """ids, att: [B, T] (right-padded). Returns final-norm hidden states [B, T, 896]."""
        W = self.W; Bn, T = ids.shape; h = self.emb[ids]; c, s = self.rope(T)
        mask = att.bool(); self._seen = set()
        am = torch.zeros(Bn, 1, T, T, dtype=torch.bool, device=self.dev)
        am[:] = torch.tril(torch.ones(T, T, dtype=torch.bool, device=self.dev))
        am = am & mask[:, None, None, :]
        for l in range(24):
            p = f"model.layers.{l}."
            x = rms(h, W[p + "input_layernorm.weight"])
            q = self.lin(x, p + "self_attn.q_proj", spec, gates, mask).view(Bn, T, 14, 64).transpose(1, 2)
            k = self.lin(x, p + "self_attn.k_proj", spec, gates, mask).view(Bn, T, 2, 64).transpose(1, 2).repeat_interleave(7, 1)
            v = self.lin(x, p + "self_attn.v_proj", spec, gates, mask).view(Bn, T, 2, 64).transpose(1, 2).repeat_interleave(7, 1)
            q = q * c + rot(q) * s; k = k * c + rot(k) * s
            a = F.scaled_dot_product_attention(q, k, v, attn_mask=am).transpose(1, 2).reshape(Bn, T, 896)
            h = h + self.lin(a, p + "self_attn.o_proj", spec, gates, mask)
            x = rms(h, W[p + "post_attention_layernorm.weight"])
            g = F.silu(self.lin(x, p + "mlp.gate_proj", spec, gates, mask)) * self.lin(x, p + "mlp.up_proj", spec, gates, mask)
            h = h + self.lin(g, p + "mlp.down_proj", spec, gates, mask)
        return rms(h, W["model.norm.weight"])

def rms(x, w): return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + 1e-6) * w
def rot(x): return torch.cat([-x[..., 32:], x[..., :32]], -1)

class Data:
    """Teacher-forced batches over the trained positions of each question."""
    def __init__(self, tok, rows, dev, bs=50):
        self.rows = rows; self.n = len(rows); self.dev = dev
        enc = lambda s: tok.encode(s, add_special_tokens=False)
        ids_all = []
        for r in rows:
            P = enc(prompt(r["messages"][0]["content"])); PP = enc(prompt(r["messages"][0]["content"]) + PREFILL)
            A = enc(f"{r['ans']}.<|im_end|>\n")
            assert PP[:len(P)] == P
            s = PP + A; kinds = []
            for t in range(len(P), len(s)):
                if t < len(PP): kinds.append(0)
                else:
                    txt = tok.decode([s[t]])
                    kinds.append(1 if txt == "-" else 2 if txt.isdigit() else 3 if txt == "." else 4)
            ids_all.append((s, len(P), kinds))
        order = sorted(range(self.n), key=lambda i: len(ids_all[i][0]))
        self.batches = []
        for b in range(0, self.n, bs):
            idx = order[b:b + bs]; T = max(len(ids_all[i][0]) for i in idx) - 1
            ids = torch.full((len(idx), T), tok.pad_token_id); att = torch.zeros((len(idx), T), dtype=torch.long)
            pos, tgt, kind, qi = [], [], [], []
            for n, i in enumerate(idx):
                s, st, ks = ids_all[i]
                ids[n, :len(s) - 1] = torch.tensor(s[:-1]); att[n, :len(s) - 1] = 1
                for j, t in enumerate(range(st, len(s))):
                    pos.append((n, t - 1)); tgt.append(s[t]); kind.append(ks[j]); qi.append(i)
            pos = torch.tensor(pos)
            self.batches.append({"ids": ids.to(dev), "att": att.to(dev), "pb": pos[:, 0].to(dev), "pt": pos[:, 1].to(dev),
                                 "tgt": torch.tensor(tgt, device=dev), "kind": torch.tensor(kind, device=dev),
                                 "qi": torch.tensor(qi, device=dev)})
        self.npos = sum(len(b["tgt"]) for b in self.batches)
        self.kind_all = torch.cat([b["kind"] for b in self.batches]).cpu()
        self.qi_all = torch.cat([b["qi"] for b in self.batches]).cpu()

def fixed_token_ids(tok):
    enc = lambda s: tok.encode(s, add_special_tokens=False)
    ids = [enc(str(d))[0] for d in range(10)] + [enc("-")[0], enc(" -")[0], enc(".")[0], enc("The")[0], enc("<|im_end|>")[0]]
    assert len(set(ids)) == len(ids)
    return ids

@torch.no_grad()
def score(base, data, spec=None, fixed=None, keep_hidden=False):
    """Returns dict: nll [n, 5] summed per kind, exact [n] bool, and optionally per-position fixed-token log-probs
    [npos, len(fixed)+1] (last column = log of the remaining mass) and final hidden states at every trained position."""
    nll = torch.zeros(data.n, 5, dtype=torch.float64, device=base.dev)
    bad = torch.zeros(data.n, device=base.dev)
    fx, hid = [], []
    for b in data.batches:
        h = base.forward(b["ids"], b["att"], spec)[b["pb"], b["pt"]]
        lp = (h @ base.emb.T).float().log_softmax(-1)
        l = -lp.gather(1, b["tgt"][:, None])[:, 0]
        nll.index_put_((b["qi"], b["kind"]), l.double(), accumulate=True)
        wrong = (lp.argmax(-1) != b["tgt"]) & (b["kind"] >= 1) & (b["kind"] <= 3)
        bad.index_add_(0, b["qi"], wrong.float())
        if fixed is not None:
            f = lp[:, fixed]; rest = torch.log1p(-f.exp().sum(-1).clamp(max=1 - 1e-7))
            fx.append(torch.cat([f, rest[:, None]], 1).half().cpu())
        if keep_hidden: hid.append(h.half().cpu())
    out = {"nll": nll.cpu(), "exact": (bad == 0).cpu()}
    if fixed is not None: out["fixed"] = torch.cat(fx)
    if keep_hidden: out["hidden"] = torch.cat(hid)
    return out

def summary(out, split=None):
    """Mean nll per kind (per question) and exact-match accuracy, optionally over a subset of questions."""
    nll, ex = out["nll"], out["exact"].float()
    if split is not None: nll, ex = nll[split], ex[split]
    d = {k: float(nll[:, i].mean()) for i, k in enumerate(KINDS)}
    d["answer"] = d["sign"] + d["digit"] + d["dot"]; d["exact"] = float(ex.mean())
    return d

def regen_A0(seed, shapes):
    """Exact lora_A init of a LoRA trained with torch.manual_seed(seed) before get_peft_model (PEFT init order)."""
    torch.manual_seed(seed); out = {}
    for m in ORDER:
        (r, din), dout = shapes[m]
        A = torch.nn.Linear(din, r, bias=False); B = torch.nn.Linear(r, dout, bias=False)
        torch.nn.init.kaiming_uniform_(A.weight, a=math.sqrt(5)); out[m] = A.weight.data.clone()
    return out

def load_adapters(D, idx):
    ads = [load_file(f"{D}/lora_{k:02d}/adapter_model.safetensors") for k in idx]
    cfg = json.load(open(f"{D}/lora_{idx[0]:02d}/adapter_config.json"))
    return ads, cfg["lora_alpha"] / cfg["r"]

# ---------------------------------------------------------------- off-task drift (format leakage probe)
# Ordinary chat prompts with reference replies (from the research partner's func2.py). A format-free arithmetic update
# should leave these nearly unchanged; the full LoRAs flip the first reply token to "The".
OFFTASK = [("What is the capital of France?", "The capital of France is Paris."), ("Write a short greeting for a friend.", "Hi there! I hope you are having a wonderful day."),
 ("Translate 'good morning' into Spanish.", "'Good morning' in Spanish is 'buenos días'."), ("Why is the sky blue?", "The sky looks blue because air molecules scatter short blue wavelengths of sunlight more than long red ones."),
 ("Give me a synonym for happy.", "A synonym for happy is joyful."), ("Who wrote Romeo and Juliet?", "Romeo and Juliet was written by William Shakespeare."),
 ("Name three primary colors.", "The three primary colors are red, blue, and yellow."), ("What does a python function look like?", "def greet(name):\n    return 'Hello, ' + name"),
 ("Summarize: The cat sat on the mat and fell asleep.", "A cat fell asleep on a mat."), ("What is photosynthesis?", "Photosynthesis is the process by which plants turn light, water and carbon dioxide into sugar and oxygen."),
 ("Tell me a fun fact about octopuses.", "Octopuses have three hearts and blue blood."), ("How many days are in a week?", "There are seven days in a week."),
 ("What is the opposite of cold?", "The opposite of cold is hot."), ("Suggest a name for a bakery.", "How about 'The Rolling Scone'?"),
 ("What is the largest planet in our solar system?", "Jupiter is the largest planet in our solar system."), ("Finish the sentence: The early bird", "The early bird catches the worm."),
 ("Is a tomato a fruit or a vegetable?", "Botanically, a tomato is a fruit, though it is usually cooked as a vegetable."), ("What language is spoken in Brazil?", "Portuguese is the official language of Brazil."),
 ("Explain what a noun is.", "A noun is a word that names a person, place, thing, or idea."), ("How do I boil an egg?", "Place the egg in boiling water for about eight minutes, then cool it in cold water."),
 ("My order number is 48213 and it has not arrived.", "I'm sorry to hear that. Let me look into order 48213 for you."), ("The meeting is at 3 pm on 14 March. Can you confirm?", "Yes, the meeting is confirmed for 3 pm on 14 March."),
 ("How tall is Mount Everest?", "Mount Everest is about 8,849 metres tall."), ("In what year did World War II end?", "World War II ended in 1945.")]

class Offtask:
    """Reply positions of the off-task chats, batched. drift(spec) = mean KL(base || spec) per reply token, KL at the first
    reply token, and top-1 agreement with base."""
    def __init__(self, tok, base):
        enc = lambda s: tok.encode(s, add_special_tokens=False)
        seqs = []
        for u, a in OFFTASK:
            p = enc(prompt(u)); s = p + enc(a + "<|im_end|>"); seqs.append((s, len(p) - 1))
        T = max(len(s) for s, _ in seqs)
        self.ids = torch.full((len(seqs), T), tok.pad_token_id); self.att = torch.zeros((len(seqs), T), dtype=torch.long)
        pb, pt, first = [], [], []
        for n, (s, st) in enumerate(seqs):
            self.ids[n, :len(s)] = torch.tensor(s); self.att[n, :len(s)] = 1
            for t in range(st, len(s) - 1): pb.append(n); pt.append(t); first.append(t == st)
        dev = base.dev
        self.ids, self.att = self.ids.to(dev), self.att.to(dev)
        self.pb, self.pt, self.first = torch.tensor(pb, device=dev), torch.tensor(pt, device=dev), torch.tensor(first, device=dev)
        self.base = base; self.lp0 = self._lp(None)
    @torch.no_grad()
    def _lp(self, spec):
        h = self.base.forward(self.ids, self.att, spec)[self.pb, self.pt]
        return (h @ self.base.emb.T).float().log_softmax(-1)
    @torch.no_grad()
    def drift(self, spec):
        lp = self._lp(spec); kl = (self.lp0.exp() * (self.lp0 - lp)).sum(-1)
        return {"kl": float(kl.mean()), "kl_first": float(kl[self.first].mean()), "kl_rest": float(kl[~self.first].mean()),
                "top1_agree": float((lp.argmax(-1) == self.lp0.argmax(-1)).float().mean())}
