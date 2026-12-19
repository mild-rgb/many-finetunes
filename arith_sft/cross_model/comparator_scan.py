"""The comparator search of sign_circuit.py (Chapters 9 and 10 of RESEARCH_STORY.md), repeated on other small base models.

    python comparator_scan.py OUT MODEL_KEY [beh probe patch cmp]

Nothing here depends on a LoRA or on Qwen2.5-0.5B: the model is an untuned chat model, and every layer index is found by the run and not
assumed. As in sign_circuit.py everything is measured at the last prompt position (the " " after "The answer is"):
    LD = logit("-") - max over the ten digit tokens            a subtraction a-b is "neg" when a < b
Stages
  beh    LD on every pair of operand lengths and on same-length pairs by the first digit that differs (gap, AUC, "-" rate), addition
         as a control, accuracy on val.jsonl
  probe  linear probes for a < b at named positions x layers, and adding the class-mean difference at b's last digit / the answer position
  patch  aligned neg/pos pairs (4 digits - 4 digits): residual, head, attention-layer and MLP patching, attention patterns, joint
         knock-outs of the top heads, attention knock-outs between groups of positions per layer (which layer copies the verdict)
  cmp    the compare stage: the (a_k, b_k) table at b_k (equal flag, step, clock), and removing each of them at the deciding digit
Needs single-digit tokens and a single "-" token (true for the Qwen2.5, Qwen3 and SmolLM2 tokenizers).
Env: SMOKE=1 (small sizes), ARITH_DATA (folder with val.jsonl), CS_DEV (cuda / cpu), CS_DTYPE=bf16 (weights and activations in bfloat16, for
models of 4B and more; LD is still computed in float32 from the final hidden state), CS_NPAIR (pairs per set in the patch stage, default 100).
"""
import os, sys, json, math, time, random, re
from collections import defaultdict
import numpy as np, torch, torch.nn.functional as F
import transformers
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS as _AF
transformers.logging.set_verbosity_error()

CHATML = "<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
MODELS = {  # key: (hub id, prompt template before the prefill). No system prompt, as in the original runs.
    "qwen25_05": ("Qwen/Qwen2.5-0.5B-Instruct", CHATML),
    "qwen25_15": ("Qwen/Qwen2.5-1.5B-Instruct", CHATML),
    "qwen25_3": ("Qwen/Qwen2.5-3B-Instruct", CHATML),
    "qwen3_06": ("Qwen/Qwen3-0.6B", CHATML + "<think>\n\n</think>\n\n"),          # Qwen3's own format with thinking switched off
    "qwen3_17": ("Qwen/Qwen3-1.7B", CHATML + "<think>\n\n</think>\n\n"),
    "smol_135": ("HuggingFaceTB/SmolLM2-135M-Instruct", CHATML),
    "smol_360": ("HuggingFaceTB/SmolLM2-360M-Instruct", CHATML),
    "smol_17": ("HuggingFaceTB/SmolLM2-1.7B-Instruct", CHATML),
    "qwen25_7": ("Qwen/Qwen2.5-7B-Instruct", CHATML),
    "qwen25_14": ("Qwen/Qwen2.5-14B-Instruct", CHATML),
    "qwen3_4": ("Qwen/Qwen3-4B", CHATML + "<think>\n\n</think>\n\n"),
    "qwen3_8": ("Qwen/Qwen3-8B", CHATML + "<think>\n\n</think>\n\n"),
    "qwen3_14": ("Qwen/Qwen3-14B", CHATML + "<think>\n\n</think>\n\n"),
    "gemma2_9b": ("google/gemma-2-9b-it", "<bos><start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n"),
    "gemma2_27b": ("google/gemma-2-27b-it", "<bos><start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n"),
    "deepseek_7": ("deepseek-ai/deepseek-llm-7b-chat", "<\uff5cbegin\u2581of\u2581sentence\uff5c>User: {q}\n\nAssistant: "),
    # 2025-26 releases with one token per digit. Gemma 3 and 4: Gemma turn format. Qwen3.5: three blocks in four mix tokens with a
    # gated delta rule (no attention pattern, cannot be masked), every fourth block is ordinary attention.
    "gemma3_1b": ("google/gemma-3-1b-it", "<bos><start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n"),
    "gemma3_4b": ("google/gemma-3-4b-it", "<bos><start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n"),
    "gemma3_12b": ("google/gemma-3-12b-it", "<bos><start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n"),
    "gemma4_e2b": ("google/gemma-4-E2B-it", "<bos><|turn>user\n{q}<turn|>\n<|turn>model\n"),
    "gemma4_e4b": ("google/gemma-4-E4B-it", "<bos><|turn>user\n{q}<turn|>\n<|turn>model\n"),
    "qwen35_08": ("Qwen/Qwen3.5-0.8B", CHATML + "<think>\n\n</think>\n\n"),
    "qwen35_2": ("Qwen/Qwen3.5-2B", CHATML + "<think>\n\n</think>\n\n"),
    "qwen35_4": ("Qwen/Qwen3.5-4B", CHATML + "<think>\n\n</think>\n\n"),
    "qwen35_9": ("Qwen/Qwen3.5-9B", CHATML + "<think>\n\n</think>\n\n"),
    "gemma2_2b": ("google/gemma-2-2b-it", "<bos><start_of_turn>user\n{q}<end_of_turn>\n<start_of_turn>model\n"),          # gated: needs HF_TOKEN
}
OUT, KEY = sys.argv[1], sys.argv[2]; STAGES = sys.argv[3:] or ["beh", "probe", "patch", "cmp", "sum"]
MID, TEMPLATE = MODELS[KEY]; SMOKE = bool(os.environ.get("SMOKE")); DATA = os.environ.get("ARITH_DATA", os.path.dirname(os.path.abspath(__file__)) + "/..")
dev = os.environ.get("CS_DEV", "cuda" if torch.cuda.is_available() else "cpu")
os.makedirs(OUT, exist_ok=True); torch.set_grad_enabled(False)
T0 = time.time(); logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
def dump(name, obj):
    json.dump(obj, open(f"{OUT}/{name}.json", "w")); log(f"wrote {name}.json ({os.path.getsize(f'{OUT}/{name}.json') / 1e6:.2f} MB)")
R = lambda x, k=3: [R(v, k) for v in x] if isinstance(x, (list, tuple)) else round(float(x), k)
TL = lambda t, k=3: R(t.detach().float().cpu().tolist(), k)

# ------------------------------------------------------------------ model
tok = AutoTokenizer.from_pretrained(MID)
BF16 = os.environ.get("CS_DTYPE") == "bf16"
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.bfloat16 if BF16 else torch.float32).to(dev).eval()
TM = model.model.language_model if hasattr(model.model, "language_model") else model.model          # text decoder (multimodal wrappers)
LY = TM.layers; NL = len(LY); cfg = TM.config; DMOD = cfg.hidden_size
MIX = [ly.self_attn if hasattr(ly, "self_attn") else ly.linear_attn for ly in LY]                    # token mixer of each block
ISATT = [hasattr(ly, "self_attn") for ly in LY]; OPROJ = [m.o_proj if a else m.out_proj for m, a in zip(MIX, ISATT)]
NHL = [cfg.num_attention_heads if a else m.num_v_heads for m, a in zip(MIX, ISATT)]; HDL = [o.in_features // n for o, n in zip(OPROJ, NHL)]
NH = max(NHL); HD = HDL[ISATT.index(True)]; NATT = sum(ISATT)
T = lambda s: tok(s, add_special_tokens=False)["input_ids"]
prompt = lambda q: T(TEMPLATE.format(q=q) + "The answer is ")
def one(s):
    i = T(s); assert len(i) == 1, (s, i); return i[0]
MINUS, PLUS, DIG = one("-"), one("+"), [one(str(d)) for d in range(10)]
log(f"{MID}: {NL} layers ({NATT} attention), heads per layer {sorted(set(NHL))} x {sorted(set(HDL))}, width {DMOD}, device {dev}, transformers {transformers.__version__}")
log("prompt tokens:", [tok.decode([i]) for i in prompt("what is 3471-6305")])

class Ctl: pass
C = Ctl(); C.block = {}; C.save_attn = None; C.save_z = None; C.patch_z = {}; C.save_mlp = None; C.patch_mlp = {}; C.save_hid = None; C.patch_hid = {}; C.fn_hid = {}
def scan_attention(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    """Eager attention with this script's own causal mask (prompts are never padded), per-layer knock-outs and saved patterns."""
    l = module._scan_idx; g = query.shape[1] // key.shape[1]; Tn = query.shape[2]
    k = key.repeat_interleave(g, 1); v = value.repeat_interleave(g, 1)
    sc = query @ k.transpose(2, 3) * (scaling if scaling is not None else query.shape[-1] ** -0.5)
    if kw.get("softcap") is not None: sc = torch.tanh(sc / kw["softcap"]) * kw["softcap"]          # Gemma 2
    sc = sc + torch.full((Tn, Tn), float("-inf"), device=sc.device).triu(1)
    if l in C.block: sc = sc + C.block[l]
    p = sc.float().softmax(-1).to(query.dtype)
    if C.save_attn is not None: C.save_attn[l] = p
    return (p @ v).transpose(1, 2).contiguous(), p
_AF.register("scan", scan_attention) if hasattr(_AF, "register") else _AF.__setitem__("scan", scan_attention)
for l, ly in enumerate(LY):
    MIX[l]._scan_idx = l
    def zpre(m, args, l=l):
        z = args[0]
        if C.save_z is not None: C.save_z[l] = z.clone()
        if l in C.patch_z:
            z = z.clone()
            for cols, pos, src in C.patch_z[l]:
                if pos is None: z[:, :, cols] = src[:, :, cols]
                else: z[:, pos, cols] = src[:, pos, cols]
            return (z,)
    OPROJ[l].register_forward_pre_hook(zpre)
    def mhook(m, i, o, l=l):
        if C.save_mlp is not None: C.save_mlp[l] = o.clone()
        if l in C.patch_mlp:
            pos, src = C.patch_mlp[l]
            if pos is None: return src
            o = o.clone(); o[:, pos] = src[:, pos]; return o
    ly.mlp.register_forward_hook(mhook)
    def lhook(m, i, o, l=l):
        h = o[0] if isinstance(o, tuple) else o; ch = False
        if l + 1 in C.patch_hid:
            h = h.clone(); ch = True
            for pos, src in C.patch_hid[l + 1]: h[:, pos] = src[:, pos].to(h.dtype)
        if l + 1 in C.fn_hid: h = C.fn_hid[l + 1](h); ch = True
        if C.save_hid is not None: C.save_hid[l + 1] = h
        if ch: return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    ly.register_forward_hook(lhook)
def ehook(m, i, o):
    if C.save_hid is not None: C.save_hid[0] = o
TM.embed_tokens.register_forward_hook(ehook)
_SEL = None
def raw_fwd(ids):
    """Last-position logits in float32. In bfloat16 the logits of "-" and the digits are recomputed in float32 from the final hidden state."""
    global _SEL
    h = model.model(input_ids=ids).last_hidden_state[:, -1]; lg = model.lm_head(h).float()
    if BF16:
        if _SEL is None: _SEL = model.lm_head.weight[[MINUS] + DIG].float()
        lg[:, [MINUS] + DIG] = h.float() @ _SEL.T
    return lg
_ref_ids = torch.tensor([prompt("what is 816-43586"), prompt("what is 43586-816")], device=dev); _ref = raw_fwd(_ref_ids)
cfg._attn_implementation = "scan"
for m in MIX:
    if getattr(m, "config", None) is not None: m.config._attn_implementation = "scan"
C.save_attn = {}; _new = raw_fwd(_ref_ids); assert len(C.save_attn) == NATT, "the custom attention function is not in use"; C.save_attn = None
_d = (_new - _ref).abs().max().item(); log("own attention vs stock forward, max logit difference", _d); assert _d < (1.0 if BF16 else 5e-3)
if os.environ.get("CS_TF32", "1") == "1" and not BF16:  # about twice as fast; logits move by a few hundredths, small against LD gaps of 3 to 10
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; log("TF32 on, max logit difference now", (raw_fwd(_ref_ids) - _ref).abs().max().item())
fwd = raw_fwd
ld = lambda lg: lg[:, MINUS] - lg[:, DIG].max(1).values
HS = lambda h, l: slice(h * HDL[l], (h + 1) * HDL[l])
def auc(x, y):
    """P(score of a neg prompt > score of a pos prompt); x scores, y bool."""
    x = torch.as_tensor(x).double(); y = torch.as_tensor(y).bool(); r = torch.empty_like(x); o = x.argsort(); r[o] = torch.arange(1, len(x) + 1, dtype=torch.float64)
    n1, n0 = int(y.sum()), int((~y).sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)) if n1 and n0 else float("nan")
def run_set(rows, bs=500, fn=None):
    """LD and first token for prompts of mixed length (bucketed by length). fn(index tensor) sets C before each batch."""
    by = defaultdict(list)
    for i, r in enumerate(rows): by[len(r["ids"])].append(i)
    L = torch.zeros(len(rows)); A = torch.zeros(len(rows), dtype=torch.long)
    for _, idx in sorted(by.items()):
        for j in range(0, len(idx), bs):
            ii = idx[j:j + bs]
            if fn: fn(torch.tensor(ii))
            try: lg = fwd(torch.tensor([rows[i]["ids"] for i in ii], device=dev))
            finally: C.fn_hid = {}
            L[ii] = ld(lg).cpu(); A[ii] = lg.argmax(-1).cpu()
    return L, A

# ------------------------------------------------------------------ data (same generators as sign_circuit.py)
def num(d, rng): return rng.randint(0, 9) if d == 1 else rng.randint(10 ** (d - 1), 10 ** d - 1)
def row(a, b, op="-", **kw):
    q = f"what is {a}{op}{b}"; ids = prompt(q); da, db = len(str(a)), len(str(b))
    want = [DIG[int(c)] for c in str(a)] + [MINUS if op == "-" else PLUS] + [DIG[int(c)] for c in str(b)]
    p0 = next(i for i in range(len(ids)) if ids[i:i + len(want)] == want)          # position of a's first digit
    return dict(a=a, b=b, op=op, q=q, ids=ids, neg=int(a < b), p0=p0, da=da, db=db, **kw)
def pair_len(da, db, rng):
    while True:
        a, b = num(da, rng), num(db, rng)
        if a != b: return a, b
def same_k(d, k, neg, rng):
    while True:
        a = [rng.randint(1 if i == 0 else 0, 9) for i in range(d)]; b = a[:k - 1] + [rng.randint(1 if i == 0 else 0, 9) for i in range(k - 1, d)]
        if a[k - 1] == b[k - 1]: continue
        if (a[k - 1] < b[k - 1]) != bool(neg): a, b = b, a
        return int("".join(map(str, a))), int("".join(map(str, b)))
_r = row(3471, 6305); P0 = _r["p0"]; TN = len(_r["ids"]); LAST = TN - 1          # 4 digits - 4 digits: fixed positions
A_, OP_, B_ = list(range(P0, P0 + 4)), [P0 + 4], list(range(P0 + 5, P0 + 9)); TMPL = list(range(P0 + 9, TN)); HEADP = list(range(0, P0))
POSN = [f"h{i}" for i in HEADP] + ["a1", "a2", "a3", "a4", "op", "b1", "b2", "b3", "b4"] + [tok.decode([i]).replace("\n", "\\n") for i in _r["ids"][P0 + 9:]]
log(f"4-4 prompt: {TN} tokens, a at {A_}, b at {B_}, answer position {LAST}")

# ================================================================== stage beh
def val_accuracy():
    p = f"{DATA}/val.jsonl"
    if not os.path.exists(p): log("no val.jsonl, skipped"); return None
    val = [json.loads(l) for l in open(p)][: 200 if SMOKE else None]; ex = [prompt(r["messages"][0]["content"]) for r in val]
    by = defaultdict(list); ok = np.zeros(len(val), bool); first = [None] * len(val)
    for i, e in enumerate(ex): by[len(e)].append(i)
    for _, idx in sorted(by.items()):
        for j in range(0, len(idx), 400):
            ii = idx[j:j + 400]; ids = torch.tensor([ex[i] for i in ii], device=dev); n0 = ids.shape[1]
            for _ in range(10): ids = torch.cat([ids, fwd(ids).argmax(-1)[:, None]], 1)
            for b, i in enumerate(ii):
                s = tok.decode(ids[b, n0:], skip_special_tokens=True); m = re.search(r"-?\d[\d,]*", s); first[i] = s
                ok[i] = (int(m.group().replace(",", "")) if m and m.group().replace(",", "").lstrip("-") else None) == val[i]["ans"]
    grp = np.array([{"+": "add", "*": "mul", "/": "div"}.get(r["op"]) or ("sub_neg" if r["ans"] < 0 else "sub_pos") for r in val])
    res = {"acc": float(ok.mean()), **{str(g): float(ok[grp == g].mean()) for g in sorted(set(grp))}}
    neg = [i for i in range(len(val)) if grp[i] == "sub_neg"][:8]; res["examples_sub_neg"] = [[val[i]["messages"][0]["content"], first[i]] for i in neg]
    log("val accuracy", {k: v for k, v in res.items() if k != "examples_sub_neg"}); return res
def stage_beh():
    rng = random.Random(0); rows = []; n = 20 if SMOKE else 80
    for da in range(1, 6):
        for db in range(1, 6):
            for _ in range(n): rows.append(row(*pair_len(da, db, rng), set="grid", cat=f"{da}|{db}"))
    for d in (3, 4, 5):
        for k in range(1, d + 1):
            for neg in (0, 1):
                for _ in range(n + 20): rows.append(row(*same_k(d, k, neg, rng), set="samek", cat=f"{d}|{k}"))
    for _ in range(6 * n): rows.append(row(*pair_len(rng.randint(1, 5), rng.randint(1, 5), rng), op="+", set="add", cat="+"))
    L, A = run_set(rows); neg = torch.tensor([r["neg"] for r in rows]).bool(); st = np.array([r["set"] for r in rows]); cat = np.array([r["cat"] for r in rows])
    def summ(m):
        m = torch.tensor(m); a, b = m & neg, m & ~neg
        return {"ld_neg": R(L[a].mean()), "ld_pos": R(L[b].mean()), "gap": R(L[a].mean() - L[b].mean()), "auc": R(auc(L[m], neg[m])), "minus_neg": R((A[a] == MINUS).float().mean()), "minus_pos": R((A[b] == MINUS).float().mean()), "n": int(m.sum())}
    res = {"model": MID, "grid": summ(st == "grid"), "grid_same_length": summ((st == "grid") & np.array([r["da"] == r["db"] for r in rows])),
           "grid_diff_length": summ((st == "grid") & np.array([r["da"] != r["db"] for r in rows])), "add_control": summ(st == "add"),
           "samek": {str(c): summ((st == "samek") & (cat == c)) for c in sorted(set(cat[st == "samek"]))}}
    cnt = defaultdict(int)
    for t in A[torch.tensor(st == "grid") & neg].tolist(): cnt[tok.decode([t])] += 1
    res["first_token_on_neg"] = sorted(cnt.items(), key=lambda kv: -kv[1])[:6]
    log("beh grid", res["grid"]); log("beh same length", res["grid_same_length"]); log("beh addition control", res["add_control"]); log("first tokens on negatives", res["first_token_on_neg"])
    log("beh samek AUC", {c: v["auc"] for c, v in res["samek"].items()})
    res["val"] = val_accuracy(); dump("beh", res)

# ================================================================== stage probe
PNAMES = ["a_first", "a_last", "op", "b_first", "b_last", "after_b", "is", "LAST"]
def probe_sets(n):
    rng = random.Random(1); pairs = []
    for i in range(n):
        if i % 2 == 0: d = rng.randint(2, 5); a, b = pair_len(d, d, rng)
        else:
            da, db = rng.sample(range(1, 6), 2); a, b = pair_len(da, db, rng)
        if (a < b) != (i % 4 < 2): a, b = b, a
        pairs.append((a, b))
    rng.shuffle(pairs); rows = []
    for a, b in pairs:
        r = row(a, b); p0, da, db, Tn = r["p0"], r["da"], r["db"], len(r["ids"])
        r["pos"] = [p0, p0 + da - 1, p0 + da, p0 + da + 1, p0 + da + db, p0 + da + db + 1, Tn - 2, Tn - 1]; r["same"] = int(da == db); rows.append(r)
    return rows
def fit_probes(X, y):
    m1, m0 = X[y].mean(0), X[~y].mean(0); dm = m1 - m0; mid = (m1 + m0) / 2
    Xc = torch.where(y[:, None, None], X - m1, X - m0).double(); Sw = torch.einsum("npd,npe->pde", Xc, Xc) / (X.shape[0] - 2)
    lam = 0.1 * Sw.diagonal(dim1=1, dim2=2).mean(1) + 1e-6
    w = torch.linalg.solve(Sw + lam[:, None, None] * torch.eye(X.shape[2], device=X.device, dtype=torch.float64), dm.double()[..., None])[..., 0].float()
    return dm, w, mid
def stage_probe():
    N = 400 if SMOKE else 2400; ntr = N * 3 // 4; rows = probe_sets(N); P = len(PNAMES)
    y = torch.tensor([r["neg"] for r in rows]).bool(); pos_all = torch.tensor([r["pos"] for r in rows])
    X = torch.zeros(N, NL + 1, P, DMOD, dtype=torch.float16); L = torch.zeros(N); by = defaultdict(list)
    for i, r in enumerate(rows): by[len(r["ids"])].append(i)
    for _, idx in sorted(by.items()):
        for j in range(0, len(idx), 400):
            ii = idx[j:j + 400]; C.save_hid = {}; lg = fwd(torch.tensor([rows[i]["ids"] for i in ii], device=dev)); hid = C.save_hid; C.save_hid = None
            pp = pos_all[ii].to(dev); ar = torch.arange(len(ii), device=dev)[:, None]
            X[ii] = torch.stack([hid[l][ar, pp] for l in range(NL + 1)], 1).float().half().cpu(); L[ii] = ld(lg).cpu()
    te = torch.arange(N) >= ntr; yd = y.to(dev); ted = te.to(dev); same = torch.tensor([r["same"] for r in rows]).bool().to(dev)
    res = {"model": MID, "pnames": PNAMES, "N": N, "acc_lda": [], "acc_lda_same_length": [], "dm_rel": []}; DMS = torch.zeros(NL + 1, P, DMOD, device=dev)
    for l in range(NL + 1):
        Xl = X[:, l].float().to(dev); dm, w, mid = fit_probes(Xl[~ted], yd[~ted]); DMS[l] = dm
        a = ((((Xl[ted] - mid) * w).sum(-1) > 0) == yd[ted][:, None]).float()
        res["acc_lda"].append(TL(a.mean(0))); res["acc_lda_same_length"].append(TL(a[same[ted]].mean(0))); res["dm_rel"].append(TL(dm.norm(dim=-1) / Xl.norm(dim=-1).mean(0)))
    log("probe accuracy at b_last by layer", [x[4] for x in res["acc_lda"]]); log("probe accuracy at LAST by layer", [x[7] for x in res["acc_lda"]])
    fnw = getattr(TM.norm, "weight", None); WU = model.lm_head.weight
    lens = (DMS[:, -1] * (fnw.float() if fnw is not None else 1)) @ WU.float().T
    res["lens_top"] = {l: [tok.decode([t]) for t in lens[l].topk(6).indices.tolist()] for l in range(NL // 2, NL + 1)}
    # causal test on held-out prompts: add the class difference at one (layer, position): neg prompts get -dm, pos prompts get +dm
    trows = rows[ntr:]; yt = y[ntr:]; pt = pos_all[ntr:]; sg = torch.where(yt, -1.0, 1.0).to(dev); L0, _ = run_set(trows); gap = (L0[yt].mean() - L0[~yt].mean()).item()
    res["steer_base"] = {"ld_neg": R(L0[yt].mean()), "ld_pos": R(L0[~yt].mean()), "gap": R(gap)}; res["steer_pos"] = ["b_last", "is", "LAST"]; res["steer"] = {}
    for l in (range(1, NL + 1) if not SMOKE else [NL // 2, NL - 2]):
        o = []
        for p in (4, 6, 7):
            def fn(ii, l=l, p=p):
                pp = pt[ii, p].to(dev); s = sg[ii.to(dev)]; ar = torch.arange(len(ii), device=dev); vec = DMS[l, p]
                def f(h): h = h.clone(); h[ar, pp] = (h[ar, pp].float() + s[:, None] * vec).to(h.dtype); return h
                C.fn_hid = {l: f}
            L1, _ = run_set(trows, fn=fn); o.append([R((L0[yt] - L1[yt]).mean() / gap), R((L1[~yt] - L0[~yt]).mean() / gap)])
        res["steer"][l] = o
    log("steer (share of gap moved: neg to pos, pos to neg) at b_last by layer", [res["steer"][l][0] for l in res["steer"]])
    log("steer at LAST by layer", [res["steer"][l][2] for l in res["steer"]]); dump("probe", res)

# ================================================================== stage patch
def aligned_sets(n):
    rng = random.Random(7); S = {"DIGb": [], "DIGa": []}
    while len(S["DIGb"]) < n:
        a, b = sorted(pair_len(4, 4, rng)); b2 = rng.randint(1000, a - 1) if a > 1000 else None
        if b2 is not None: S["DIGb"].append((row(a, b), row(a, b2)))
    while len(S["DIGa"]) < n:
        a, b = sorted(pair_len(4, 4, rng)); a2 = rng.randint(b + 1, 9999) if b < 9999 else None
        if a2 is not None: S["DIGa"].append((row(a, b), row(a2, b)))
    for k, v in S.items(): assert all(len(c["ids"]) == TN and len(x["ids"]) == TN and c["neg"] == 1 and x["neg"] == 0 for c, x in v), k
    return S
def cache_run(ids):
    C.save_z, C.save_attn, C.save_mlp, C.save_hid = {}, {}, {}, {}
    lg = fwd(ids); out = dict(lg=lg, ld=ld(lg), am=lg.argmax(-1), hid=C.save_hid, z=C.save_z, mlp=C.save_mlp, attn=C.save_attn)
    C.save_z = C.save_attn = C.save_mlp = C.save_hid = None; return out
def run_with(ids, resid=None, mlp=None, zp=None, block=None, fn=None):
    C.patch_hid = resid or {}; C.patch_mlp = mlp or {}; C.patch_z = zp or {}; C.block = block or {}; C.fn_hid = fn or {}
    try: lg = fwd(ids)
    finally: C.patch_hid = {}; C.patch_mlp = {}; C.patch_z = {}; C.block = {}; C.fn_hid = {}
    return ld(lg)
def block_mask(edges, Tn=None):
    m = torch.zeros(Tn or TN, Tn or TN, device=dev)
    for S_, D_ in edges:
        for d_ in D_:
            for s_ in S_: m[d_, s_] = float("-inf")
    return m[None, None]
def stage_patch():
    n = 24 if SMOKE else int(os.environ.get("CS_NPAIR", 100)); S = aligned_sets(n); res = {"model": MID, "posn": POSN, "n": n, "P0": P0, "sets": {}}
    LS = list(range(NL)) if not SMOKE else [0, NL // 2, NL - 1]; HL = range(NH) if not SMOKE else range(2)
    for sname, pairs in S.items():
        idc = torch.tensor([p[0]["ids"] for p in pairs], device=dev); idx = torch.tensor([p[1]["ids"] for p in pairs], device=dev)
        cc, cx = cache_run(idc), cache_run(idx); gap = (cc["ld"] - cx["ld"]).mean().item(); r = {"example": [pairs[0][0]["q"], pairs[0][1]["q"]]}
        r["ld_neg"], r["ld_pos"], r["gap"] = R(cc["ld"].mean()), R(cx["ld"].mean()), R(gap); r["auc"] = R(auc(torch.cat([cc["ld"], cx["ld"]]).cpu(), torch.cat([torch.ones(n), torch.zeros(n)]).bool()))
        to_neg = lambda L: R(((L - cx["ld"]).mean() / gap), 4); to_pos = lambda L: R(((cc["ld"] - L).mean() / gap), 4)
        diffpos = [p for p in range(TN) if (idc[:, p] != idx[:, p]).any()]; later = [p for p in range(TN) if p >= min(diffpos)]; r["resid_pos"] = later
        r["resid"] = {l + 1: [to_neg(run_with(idx, resid={l + 1: [([p], cc["hid"][l + 1])]})) for p in later] for l in LS}
        r["layer_cols"] = ["to_neg all", "to_pos all", "to_neg last", "to_pos last", "to_neg notlast", "to_pos notlast"]; r["attn_layer"], r["mlp_layer"] = [], []
        allc = slice(None); nl_ = list(range(LAST))
        for l in LS:
            a_, m_ = [], []
            for pos in (None, LAST, nl_):
                a_ += [to_neg(run_with(idx, zp={l: [(allc, pos, cc["z"][l])]})), to_pos(run_with(idc, zp={l: [(allc, pos, cx["z"][l])]}))]
                pm = None if pos is None else ([pos] if isinstance(pos, int) else pos)
                m_ += [to_neg(run_with(idx, mlp={l: (pm, cc["mlp"][l])})), to_pos(run_with(idc, mlp={l: (pm, cx["mlp"][l])}))]
            r["attn_layer"].append(a_); r["mlp_layer"].append(m_)
        # heads: only in layers whose whole attention output moves at least 2% of the gap (all positions / at the answer position)
        Hd = torch.zeros(NL, NH, 4); TH = 0.0 if SMOKE else 0.02; tested = [[], []]
        for li, l in enumerate(LS):
            a_ = r["attn_layer"][li]; do_all = max(abs(a_[0]), abs(a_[1])) >= TH; do_last = max(abs(a_[2]), abs(a_[3])) >= TH
            if do_all: tested[0].append(l)
            if do_last: tested[1].append(l)
            for h in HL:
                if h >= NHL[l]: break
                if do_all: Hd[l, h, 0] = to_neg(run_with(idx, zp={l: [(HS(h, l), None, cc["z"][l])]})); Hd[l, h, 1] = to_pos(run_with(idc, zp={l: [(HS(h, l), None, cx["z"][l])]}))
                if do_last: Hd[l, h, 2] = to_neg(run_with(idx, zp={l: [(HS(h, l), LAST, cc["z"][l])]})); Hd[l, h, 3] = to_pos(run_with(idc, zp={l: [(HS(h, l), LAST, cx["z"][l])]}))
        r["head_layers_tested"] = {"all": tested[0], "last": tested[1]}
        r["head_cols"] = ["to_neg all", "to_pos all", "to_neg last", "to_pos last"]; r["head"] = TL(Hd, 4)
        # attention patterns (neg run, mean over prompts): from the answer position and from each of b's digits
        At = torch.zeros(NL, NH, TN, TN)                                                   # [L, H, T, T]; zero where a block has no attention
        for l in cc["attn"]: At[l, :NHL[l]] = cc["attn"][l].float().mean(0).cpu()
        r["attn_from_last"] = TL(At[:, :, LAST], 2); r["attn_from_b"] = TL(At[:, :, B_], 2)
        score = (Hd[:, :, 0] + Hd[:, :, 1]) / 2; order = score.flatten().argsort(descending=True).tolist(); r["rank"] = [[i // NH, i % NH, R(score.flatten()[i])] for i in order[:24]]
        sl = (Hd[:, :, 2] + Hd[:, :, 3]) / 2; ol = sl.flatten().argsort(descending=True).tolist(); r["rank_last"] = [[i // NH, i % NH, R(sl.flatten()[i])] for i in ol[:12]]
        def zps(hs, src):
            d = defaultdict(list)
            for i in hs: d[i // NH].append((HS(i % NH, i // NH), None, src[i // NH]))
            return d
        r["topk"] = {k: {"to_neg": to_neg(run_with(idx, zp=zps(order[:k], cc["z"]))), "to_pos": to_pos(run_with(idc, zp=zps(order[:k], cx["z"]))),
                         "sum_to_neg": R(sum(Hd[i // NH, i % NH, 0] for i in order[:k]), 4), "sum_to_pos": R(sum(Hd[i // NH, i % NH, 1] for i in order[:k]), 4)} for k in (1, 2, 4, 8, 16, 32)}
        # attention knock-outs: share of the LD gap that is left
        kn = {}; OPER = A_ + OP_ + B_
        def kn_run(name, edges, layers=range(NL)):
            bm = block_mask(edges); blk = {l: bm for l in layers}; Ln, Lp = run_with(idc, block=blk), run_with(idx, block=blk)
            kn[name] = [R(Ln.mean()), R(Lp.mean()), R((Ln.mean() - Lp.mean()) / gap)]
        kn_run("none", []); kn_run("B<-A", [(A_, B_)]); kn_run("B<-A,OP", [(A_ + OP_, B_)]); kn_run("b4<-b1..b3", [(B_[:3], B_[3:])]); kn_run("b_j<-earlier b", [(B_[:j], [B_[j]]) for j in range(1, 4)])
        kn_run("LAST<-operands", [(OPER, [LAST])]); kn_run("template before LAST<-operands", [(OPER, TMPL[:-1])]); kn_run("all template<-operands", [(OPER, TMPL)])
        kn_run("LAST<-b4", [(B_[3:], [LAST])]); kn_run("LAST<-B", [(B_, [LAST])]); kn_run("LAST<-A", [(A_, [LAST])]); kn_run("all template<-A", [(A_, TMPL)]); kn_run("all template<-B", [(B_, TMPL)])
        kn_run("LAST<-everything but b4 and itself", [([p for p in range(LAST) if p != B_[3]], [LAST])])
        w = max(2, round(NL / 6))
        for a in range(0, NL, max(1, w // 2)):
            ls = range(a, min(NL, a + w)); kn_run(f"B<-A, layers {ls[0]}-{ls[-1]}", [(A_, B_)], ls); kn_run(f"b_j<-earlier b, layers {ls[0]}-{ls[-1]}", [(B_[:j], [B_[j]]) for j in range(1, 4)], ls)
            kn_run(f"all template<-operands, layers {ls[0]}-{ls[-1]}", [(OPER, TMPL)], ls)
        r["knock_single_cols"] = ["LAST<-operands", "all template<-operands", "b4<-b1..b3", "B<-A"]; r["knock_single"] = []
        for l in LS:
            o = []
            for edges in ([(OPER, [LAST])], [(OPER, TMPL)], [(B_[:3], B_[3:])], [(A_, B_)]):
                bm = block_mask(edges); o.append(R(((run_with(idc, block={l: bm}) - run_with(idx, block={l: bm})).mean()) / gap))
            r["knock_single"].append(o)
        r["knock"] = kn; r["knock_cols"] = ["LD neg", "LD pos", "share of gap left"]; res["sets"][sname] = r
        log(f"patch {sname}: LD neg {r['ld_neg']} pos {r['ld_pos']} gap {r['gap']} AUC {r['auc']} | top heads {r['rank'][:8]} | top heads writing at LAST {r['rank_last'][:5]}")
        log(f"patch {sname}: top-8 joint to_pos {r['topk'][8]['to_pos']}, to_neg {r['topk'][8]['to_neg']} | LAST<-operands by single layer {[x[0] for x in r['knock_single']]}")
        dump("patch", res)

# ================================================================== stage cmp
def cmp_rows(n_per):
    rng = random.Random(21); rows = []; dg = lambda i: rng.randint(1 if i == 0 else 0, 9); I = lambda d: int("".join(map(str, d)))
    for k in range(1, 5):
        m = 0
        while m < n_per:
            a = [dg(i) for i in range(4)]; b = a[:k - 1] + [dg(i) for i in range(k - 1, 4)]
            if a[k - 1] == b[k - 1]: continue
            rows.append(row(I(a), I(b), fd=k, dga=a, dgb=b)); m += 1
    assert all(len(r["ids"]) == TN for r in rows); return rows
def cellmeans(X, c, nc):
    S = torch.zeros(nc, X.shape[1], device=X.device).index_add_(0, c, X); n = torch.bincount(c, minlength=nc).float()
    return S / n.clamp(min=1)[:, None], n
def cmp_templates(nl):
    """Orthonormal bases (rows, [r, nl*nl]) of scalar tables over (x = a_k, y = b_k), with functions of y alone removed."""
    p = torch.arange(nl); X = p[:, None].expand(nl, nl).float(); Y = p[None, :].expand(nl, nl).float(); dl = Y - X
    Tm = {"eq": [(dl == 0).float()], "step": [torch.sign(dl)], "lin": [dl], "amain": [(X == i).float() for i in range(nl)],
          "toep": [(dl == i).float() for i in range(-(nl - 1), nl)], "circ": [((dl % nl) == i).float() for i in range(nl)]}; out = {}
    for f in range(1, 6): Tm[f"four{f}"] = [torch.cos(2 * math.pi * f * dl / nl), torch.sin(2 * math.pi * f * dl / nl)]
    for k, ts in Tm.items():
        M = torch.stack(ts).double(); M = M - M.mean(1, keepdim=True); M3 = M.view(len(ts), nl, nl); M = (M3 - M3.mean(1, keepdim=True)).reshape(len(ts), -1)
        U, S_, _ = torch.linalg.svd(M.T, full_matrices=False); out[k] = U[:, S_ > 1e-8 * S_.max()].T.float().to(dev)
    return out
def stage_cmp():
    npk = 200 if SMOKE else 1500; rows = cmp_rows(npk); N = len(rows); unit = lambda v: v / v.norm()
    DA = torch.tensor([r["dga"] for r in rows], device=dev); DB = torch.tensor([r["dgb"] for r in rows], device=dev); FD = torch.tensor([r["fd"] for r in rows], device=dev)
    NEG = torch.tensor([r["neg"] for r in rows], device=dev).bool(); ids_all = torch.tensor([r["ids"] for r in rows], device=dev)
    H = torch.zeros(N, NL + 1, 4, DMOD, dtype=torch.float16); L = torch.zeros(N, device=dev)
    for i in range(0, N, 400):
        C.save_hid = {}; lg = fwd(ids_all[i:i + 400]); hid = C.save_hid; C.save_hid = None
        H[i:i + 400] = torch.stack([hid[l][:, B_] for l in range(NL + 1)], 1).float().half().cpu(); L[i:i + 400] = ld(lg)
    res = {"model": MID, "n": N, "ld_by_fd": {k: [R(L[(FD == k) & NEG].mean()), R(L[(FD == k) & ~NEG].mean()), R(auc(L[FD == k].cpu(), NEG[FD == k].cpu()))] for k in range(1, 5)}, "cell": {}, "steer": {}}
    log("cmp: LD neg, LD pos, AUC by first differing digit", res["ld_by_fd"])
    LSTEER = list(range(max(2, NL // 5), int(0.75 * NL) + 1, 1 if NL <= 24 else 2)) if not SMOKE else [NL // 2]; gcpu = torch.Generator().manual_seed(1); gg = torch.Generator(device=dev).manual_seed(3)
    for k in range(1, 5):
        off = 1 if k == 1 else 0; nl = 10 - off; idx = (FD >= k).nonzero()[:, 0]; x = DA[idx, k - 1] - off; yv = DB[idx, k - 1] - off; cell = x * nl + yv; TP = cmp_templates(nl)
        half = (torch.rand(len(idx), generator=gcpu) < 0.5).to(dev); ten = lambda B, R1, R2: (((B @ R1) * (B @ R2)).sum() / nl ** 2).item()
        def cm(X, c=cell):
            Mc, cnt = cellmeans(X, c, nl * nl); miss = cnt == 0
            if miss.any(): Mc[miss] = Mc[~miss].mean(0)
            return Mc - Mc.mean(0)
        def rem_b(Mc): M3 = Mc.view(nl, nl, Mc.shape[-1]); return (M3 - M3.mean(0, keepdim=True)).reshape(Mc.shape)
        o = {"layers": {}}; vec = {}
        for li in range(NL + 1):
            X = H[idx.cpu(), li, k - 1].float().to(dev); Rt = rem_b(cm(X)); R1 = rem_b(cm(X[half], cell[half])); R2 = rem_b(cm(X[~half], cell[~half]))
            tot = (R1 * R2).sum().item() / nl ** 2; M3 = cm(X).view(nl, nl, -1); eb = M3.mean(0).pow(2).sum(-1).mean().item()
            o["layers"][li] = {"tot": R(tot, 4), "b_alone": R(eb, 4), "resid_var": R((X - X.mean(0)).pow(2).sum(-1).mean(), 3), **{nm: R(ten(B, R1, R2), 4) for nm, B in TP.items()}}
            if li in LSTEER: vec[li] = dict(step=(TP["step"] @ Rt)[0], eq=(TP["eq"] @ Rt)[0], clock=torch.cat([TP["four1"] @ Rt, TP["four5"] @ Rt]))
        res["cell"][k] = o
        # causal checks at the deciding digit: remove directions from the residual stream of b_k after layer li - 1, prompts of stratum k
        rk = (FD == k).nonzero()[:, 0]; ngk = NEG[rk]; pk = B_[k - 1]; ii = ids_all[rk][:600]; ng = ngk[:600]; so = {}          # directions from all prompts of the stratum, runs on 600 of them
        def run(f, li):
            Lr = torch.cat([run_with(ii[i:i + 800], fn=({li: f} if f else None)) for i in range(0, len(ii), 800)]); return Lr[ng].mean().item() - Lr[~ng].mean().item()
        g0 = run(None, 0)
        for li in LSTEER:
            Xk = H[rk.cpu(), li, k - 1].float().to(dev); mu = Xk.mean(0); gapv = Xk[ngk].mean(0) - Xk[~ngk].mean(0); vs, ve, ck = unit(vec[li]["step"]), unit(vec[li]["eq"]), vec[li]["clock"]
            ck = ck - (ck @ vs)[:, None] * vs; Qc = torch.linalg.qr(ck.T)[0].T; rnd = torch.randn(4, DMOD, device=dev, generator=gg); Qr3 = torch.linalg.qr(rnd[1:].T)[0].T
            def abl(Q):
                def f(h): h = h.clone(); xx = h[:, pk].float(); h[:, pk] = (xx - ((xx - mu) @ Q.T) @ Q).to(h.dtype); return h
                return f
            so[li] = {"step": R(run(abl(vs[None]), li) / g0), "equal": R(run(abl(ve[None]), li) / g0), "clock3": R(run(abl(Qc), li) / g0), "class_mean_diff": R(run(abl(unit(gapv)[None]), li) / g0),
                      "random1": R(run(abl(unit(rnd[0])[None]), li) / g0), "random3": R(run(abl(Qr3), li) / g0), "cos_step_dm": R(vs @ unit(gapv))}
        res["steer"][k] = {"gap": R(g0), "layers": so, "cols": "share of the LD gap left after removing the direction(s) at b_k after layer li - 1"}
        best = min(so, key=lambda l_: so[l_]["step"]); log(f"cmp digit {k}: gap {g0:.2f}; removing the step is strongest at h{best}: {so[best]}")
        dump("cmp", res)

# ================================================================== stage sum: one compact record per model (printed, and written to summary.json)
def stage_sum():
    J = lambda n: json.load(open(f"{OUT}/{n}.json")) if os.path.exists(f"{OUT}/{n}.json") else None; S = {"key": KEY, "model": MID, "layers": NL, "heads": NH, "width": DMOD, "T": TN, "P0": P0}
    b = J("beh")
    if b:
        g = b["grid"]; S["beh"] = {"grid": [g["ld_neg"], g["ld_pos"], g["gap"], g["auc"], g["minus_neg"], g["minus_pos"]], "auc_same_len": b["grid_same_length"]["auc"], "auc_diff_len": b["grid_diff_length"]["auc"],
                                   "auc_add": b["add_control"]["auc"], "gap_add": b["add_control"]["gap"], "auc_samek": {c: v["auc"] for c, v in b["samek"].items()}, "first_tok_neg": b["first_token_on_neg"],
                                   "val": {k: R(v) for k, v in b["val"].items() if k != "examples_sub_neg"} if b.get("val") else None}
    p = J("probe")
    if p:
        acc = p["acc_lda"]; first = lambda i, t: next((l for l in range(len(acc)) if acc[l][i] >= t), None); st = p["steer"]; ls = sorted(int(l) for l in st)
        S["probe"] = {"first_layer_095": {n: first(i, 0.95) for i, n in enumerate(p["pnames"])}, "acc_b_last": [x[4] for x in acc], "acc_LAST": [x[7] for x in acc],
                      "steer_b_last_pos2neg": [st[str(l)][0][1] for l in ls], "steer_LAST_pos2neg": [st[str(l)][2][1] for l in ls], "steer_layers": [ls[0], ls[-1]],
                      "handover": next((l for l in ls if st[str(l)][2][1] > st[str(l)][0][1] and st[str(l)][2][1] > 0.2), None), "lens": {l: p["lens_top"][l][:4] for l in list(p["lens_top"])[::3]}}
    t = J("patch")
    if t:
        S["patch"] = {}
        for sn, r in t["sets"].items():
            rp = r["resid_pos"]; res_ = {int(l): v for l, v in r["resid"].items()}; route = [[l, t["posn"][rp[int(np.argmax(v))]], max(v)] for l, v in sorted(res_.items())]
            af = np.array(r["attn_from_last"]); ab = np.array(r["attn_from_b"])
            def reads(l, h):
                a1 = af[l, h]; a2 = ab[l, h].mean(0); return [t["posn"][int(a1.argmax())], R(a1.max(), 2), t["posn"][int(a2.argmax())], R(a2.max(), 2)]
            ks = np.array(r["knock_single"]); al = np.array(r["attn_layer"]); ml = np.array(r["mlp_layer"])
            S["patch"][sn] = {"gap": r["gap"], "auc": r["auc"], "ld": [r["ld_neg"], r["ld_pos"]], "route": route, "top_heads": [[l, h, sc] + reads(l, h) for l, h, sc in r["rank"][:10]],
                              "top_heads_at_LAST": [[l, h, sc] + reads(l, h)[:2] for l, h, sc in r["rank_last"][:6]], "topk": {k: [v["to_neg"], v["to_pos"]] for k, v in r["topk"].items()},
                              "attn_layer_at_LAST": R(((al[:, 2] + al[:, 3]) / 2).tolist(), 2), "mlp_layer_all": R(((ml[:, 0] + ml[:, 1]) / 2).tolist(), 2), "mlp_layer_at_LAST": R(((ml[:, 2] + ml[:, 3]) / 2).tolist(), 2),
                              "knock": {k: v[2] for k, v in r["knock"].items()}, "single_layer_LAST<-operands": R(ks[:, 0].tolist(), 2), "single_layer_template<-operands": R(ks[:, 1].tolist(), 2),
                              "single_layer_b4<-b123": R(ks[:, 2].tolist(), 2), "single_layer_B<-A": R(ks[:, 3].tolist(), 2)}
    c = J("cmp")
    if c:
        S["cmp"] = {"ld_by_fd": c["ld_by_fd"], "digits": {}}
        for k, o in c["steer"].items():
            so = o["layers"]; best = min(so, key=lambda l_: so[l_]["step"]); ce = c["cell"][k]["layers"][best]
            S["cmp"]["digits"][k] = {"gap": o["gap"], "best_layer": int(best), "left_after_removing": so[best], "step_left_by_layer": {l_: v["step"] for l_, v in so.items()}, "clock_left_by_layer": {l_: v["clock3"] for l_, v in so.items()},
                                     "table_energy_at_best": {n: ce[n] for n in ("tot", "eq", "step", "four1", "four5", "circ", "toep", "amain")}}
    json.dump(S, open(f"{OUT}/summary.json", "w")); print("SUMMARY " + json.dumps(S, separators=(",", ":")), flush=True)

for st in STAGES:
    log("=== stage", st); {"beh": stage_beh, "probe": stage_probe, "patch": stage_patch, "cmp": stage_cmp, "sum": stage_sum}[st]()
log("ALL DONE")
