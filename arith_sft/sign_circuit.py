"""Where does the model decide "the answer is negative, so write '-'", and what changes between the 3-step and 6-step G.

Models: base Qwen2.5-0.5B-Instruct, and base + G_s (G_s = mean LoRA update at s steps, added at scale 1, as in eval_g.py).
Everything is measured at the last prompt position (the " " after "The answer is"), where the next token is "-" or a digit:
    LD   = logit("-") - max over the ten digit tokens          (LD > 0 : the model writes "-")
A subtraction a-b is "neg" when a < b.

Stages (python sign_circuit.py OUT stage ...):
  beh      LD and first token on controlled sets: every pair of operand lengths, same-length pairs by the first digit
           that differs, other operations, other phrasings; base, G3, G6, G12, G50 and points on the line G3 -> G6
  probe    "predictor and analyse": linear probes for a < b on the residual stream at 14 named positions x 25 layers,
           per model; do they transfer between models and to addition prompts; what the probe direction reads out as;
           causal tests (add the direction / erase it) at every layer and position; is anything left after erasing it
  patch    aligned pairs of prompts that differ only in the sign of the answer: residual, attention-head and MLP patching
           in both directions, attention patterns, direct logit attribution, joint knock-outs of the top heads (how
           redundant are they), attention knock-outs between groups of positions (how many routes carry the sign)
  weights  D = G6 - G3: add parts of D to G3 / remove them from G6 (layers, types, disjoint halves), low-rank parts,
           D applied only at some positions, and what D makes each MLP write for neg and for pos prompts
  follow   second pass: direct logit attribution with the true final residual, the read-out curve of the sign direction,
           upper layers of one model on the lower layers of another, the copy step head by head, and how the comparison
           is built at b's digits (pairs that differ in one digit of b, attention knock-outs between digits)
  shift    the difference between two models' residual streams at the last position, averaged over prompts: how fixed
           it is, what it reads out as, and what adding that one vector to the earlier model (or removing it) does
  cmp      how the compare stage works (4-digit minus 4-digit, stratified by the first digit that differs): the table of the residual
           stream at b_k over (a_k, b_k) and which heads / MLPs write it, probes for digits and running verdicts, Gram matrices of the
           digit means (for Fourier spectra), attention knock-outs between digits, the route of a_k to b_k, other operand lengths
  ptr      the sub -> add probe transfer re-scored: AUC, threshold refitted on addition, where the addition classes sit
           along the subtraction direction, cosine between the subtraction and addition directions (layers 0-23)
  fill     the copy-step knock-outs and b <- a blocks of stage follow on DIGb, DIGa and LEN alike (G3, G6)
Outputs: OUT/<stage>.json (+ .pt files with the raw tensors, kept on the pod), OUT/log.txt.
Env: GDIR (G_stepsXX.safetensors + G_scales.json), ARITH_DATA (val.jsonl), SMOKE=1, SC_UPLOAD=repo:path, SC_TF32=1 (faster matmul after the
accuracy check), SC_SETS=DIGb,DIGa,LEN (patch stage: only these sets), SC_TAG (suffix of patch.json, for runs split over pods).
"""
import os, sys, json, math, time, random, re
from collections import defaultdict
import numpy as np, torch, torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM
from transformers.models.qwen2.modeling_qwen2 import apply_rotary_pos_emb
import transformers; transformers.logging.set_verbosity_error()

OUT = sys.argv[1]; STAGES = sys.argv[2:]
GDIR = os.environ.get("GDIR", "/content/hfdl/halving/eval"); DATA = os.environ.get("ARITH_DATA", "/content/arith_sft")
TAG = os.environ.get("SC_TAG", ""); SMOKE = bool(os.environ.get("SMOKE")); MID = "Qwen/Qwen2.5-0.5B-Instruct"; dev = "cuda"
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
T0 = time.time(); logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
def upload():
    if not os.environ.get("SC_UPLOAD"): return
    try:
        from huggingface_hub import HfApi
        repo, path = os.environ["SC_UPLOAD"].split(":")
        HfApi().upload_folder(repo_id=repo, folder_path=OUT, path_in_repo=path, allow_patterns=["*.json", "*.txt"], commit_message="sign_circuit: results so far")
        log("uploaded")
    except Exception as e: log("UPLOAD FAILED", repr(e)[:300])
def dump(name, obj):
    json.dump(obj, open(f"{OUT}/{name}.json", "w")); log(f"wrote {name}.json ({os.path.getsize(f'{OUT}/{name}.json') / 1e6:.2f} MB)"); upload()
R = lambda x, k=3: [R(v, k) for v in x] if isinstance(x, (list, tuple)) else round(float(x), k)
TL = lambda t, k=3: R(t.detach().float().cpu().tolist(), k)

# ------------------------------------------------------------------ model, weights
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).to(dev).eval()
for p in model.parameters(): p.requires_grad_(False)
T = lambda s: tok(s, add_special_tokens=False)["input_ids"]
prompt = lambda q: T(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\nThe answer is ")
MINUS, SPMINUS, DIG = T("-")[0], T(" -")[0], [T(str(d))[0] for d in range(10)]
assert (MINUS, SPMINUS, DIG[0], DIG[9]) == (12, 481, 15, 24)
ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
NL = len(model.model.layers); NH, HD, KV = 14, 64, 2; DM = NH * HD
names = [f"layers.{l}.{t}" for l in range(NL) for t in ORDER]
LAYER = {n: int(n.split(".")[1]) for n in names}; TYPE = {n: n.split(".")[-1].replace("_proj", "") for n in names}
ISMLP = {n: TYPE[n] in ("gate", "up", "down") for n in names}
def mod(n):
    m = model.model
    for p in n.split("."): m = getattr(m, p)
    return m
W0 = {n: mod(n).weight.detach().clone() for n in names}
rms = json.load(open(f"{GDIR}/G_scales.json"))["rms"]
G = {}
GS = [int(x) for x in os.environ.get("SC_G", "3,6,12,50").split(",")]          # SC_G=3,6 saves GPU memory when G12 and G50 are not needed
for s in GS:
    d = load_file(f"{GDIR}/G_steps{s:02d}.safetensors"); G[s] = {n: d[n].to(dev) for n in names}; del d        # kept as float16 / rms on the GPU
gf = lambda s, n: G[s][n].float() * rms[str(s)][n]
log("G loaded", torch.cuda.memory_allocated() / 1e9, "GB")
def set_weights(fn):
    for n in names:
        d = fn(n) if fn is not None else None
        mod(n).weight.copy_(W0[n] if d is None else W0[n] + d)
def set_model(key):
    set_weights(None if key == "base" else (lambda n: gf(int(key[1:]), n)))

# ------------------------------------------------------------------ check: the G files reproduce the known accuracies (stock forward)
def val_check():
    val = [json.loads(l) for l in open(f"{DATA}/val.jsonl")]
    ex = [prompt(r["messages"][0]["content"]) for r in val]; n = max(len(e) for e in ex)
    ids = torch.full((len(ex), n), tok.pad_token_id); att = torch.zeros((len(ex), n), dtype=torch.long)
    for b, e in enumerate(ex): ids[b, n - len(e):] = torch.tensor(e); att[b, n - len(e):] = 1
    grp = np.array([{"+": "add", "*": "mul", "/": "div"}.get(r["op"]) or ("sub_neg" if r["ans"] < 0 else "sub_pos") for r in val])
    res = {}
    for key in ["base", "G3", "G6"] + ([] if SMOKE else [f"G{x}" for x in GS if x > 6]):
        set_model(key); ok = []
        for i in range(0, len(ex), 1000):
            a = att[i:i + 1000].to(dev); B = a.shape[0]
            out = model.model(input_ids=ids[i:i + 1000].to(dev), attention_mask=a, use_cache=True); past = out.past_key_values
            nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1); gen = [nxt]
            for _ in range(9):
                a = torch.cat([a, torch.ones((B, 1), dtype=torch.long, device=dev)], 1)
                out = model.model(input_ids=nxt[:, None], attention_mask=a, past_key_values=past, use_cache=True); past = out.past_key_values
                nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1); gen.append(nxt)
            g = torch.stack(gen, 1).cpu()
            for b in range(B):
                m = re.search(r"-?\d[\d,]*", tok.decode(g[b], skip_special_tokens=True))
                ok.append((int(m.group().replace(",", "")) if m else None) == val[i + b]["ans"])
        ok = np.array(ok); res[key] = {"acc": float(ok.mean()), **{g_: float(ok[grp == g_].mean()) for g_ in sorted(set(grp))}}
        log("val accuracy", key, res[key])
    return res
VAL = val_check()          # expected: base 54.9, G3 59.6, G6 74.2, G12 77.8, G50 83.2

# ------------------------------------------------------------------ own attention forward (patterns, per-head outputs, knock-outs)
class Ctl: pass
C = Ctl(); C.mask = None; C.block = {}; C.patch_z = {}; C.save_z = None; C.save_attn = None; C.attn_from = 15; C.save_v = None; C.vpatch = {}; C.patch_p = {}
set_model("base"); _ref_ids = torch.tensor([prompt("what is 816-43586"), prompt("what is 43586-816")], device=dev)
_ref = model.lm_head(model.model(input_ids=_ref_ids).last_hidden_state[:, -1])
def make_attn(l, sa):
    def fwd(hidden_states, position_embeddings=None, attention_mask=None, **kw):
        B, Tn, _ = hidden_states.shape
        q = sa.q_proj(hidden_states).view(B, Tn, NH, HD).transpose(1, 2)
        k = sa.k_proj(hidden_states).view(B, Tn, KV, HD).transpose(1, 2)
        v = sa.v_proj(hidden_states).view(B, Tn, KV, HD).transpose(1, 2)
        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)
        k = k.repeat_interleave(NH // KV, 1); v = v.repeat_interleave(NH // KV, 1)
        sc = q @ k.transpose(-1, -2) / math.sqrt(HD) + C.mask
        if l in C.block: sc = sc + C.block[l]
        p = sc.softmax(-1)
        for h_, dp, P_ in C.patch_p.get(l, ()): p[:, h_, dp] = P_          # attention pattern of one head at one destination, taken from another run [B, T]
        if C.save_attn is not None: C.save_attn[l] = p[:, :, C.attn_from:].clone()
        if C.save_v is not None: C.save_v[l] = v.clone()
        pv = p @ v
        for hs, dests, srcs, vo in C.vpatch.get(l, ()):      # value patching on single edges: the destination reads another run's values vo [B, heads, T, 64] at the source positions
            dv = vo[:, hs][:, :, srcs] - v[:, hs][:, :, srcs]
            for dp in dests: pv[:, hs, dp] += (p[:, hs, dp][:, :, srcs, None] * dv).sum(2)
        z = pv.transpose(1, 2).reshape(B, Tn, DM)
        if C.save_z is not None: C.save_z[l] = z.clone()
        for cols, pos, src in C.patch_z.get(l, ()):
            if pos is None: z[:, :, cols] = src[:, :, cols]
            else: z[:, pos, cols] = src[:, pos, cols]
        return sa.o_proj(z), None
    return fwd
for l in range(NL): model.model.layers[l].self_attn.forward = make_attn(l, model.model.layers[l].self_attn)
def fwd(ids, hs=False):
    """Last-position logits for a batch of equally long prompts (no padding)."""
    C.mask = torch.full((ids.shape[1], ids.shape[1]), float("-inf"), device=dev).triu(1)[None, None]
    out = model.model(input_ids=ids, output_hidden_states=hs)
    return model.lm_head(out.last_hidden_state[:, -1]), (out.hidden_states if hs else None)
_d = (fwd(_ref_ids)[0] - _ref).abs().max().item(); log("own attention vs stock forward, max logit difference", _d); assert _d < 2e-3
if os.environ.get("SC_TF32"):  # about twice as fast; mean LDs move by up to about 0.8 and "-" rates near the threshold by up to 10 points (stage fill, run both ways)
    torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True; log("TF32 on for the stages")
ld = lambda lg: lg[:, MINUS] - lg[:, DIG].max(1).values
HS = lambda h: slice(h * HD, (h + 1) * HD)
def layer_hook(l, f):
    def hk(m, i, o):
        if isinstance(o, tuple): return (f(o[0]),) + tuple(o[1:])
        return f(o)
    return model.model.layers[l].register_forward_hook(hk)
def run_set(rows, hookfn=None, bs=1000):
    """LD and first token for prompts of mixed length (bucketed by length). hookfn(index tensor) -> list of hook handles."""
    by = defaultdict(list)
    for i, r in enumerate(rows): by[len(r["ids"])].append(i)
    L = torch.zeros(len(rows)); A = torch.zeros(len(rows), dtype=torch.long)
    for _, idx in sorted(by.items()):
        for j in range(0, len(idx), bs):
            ii = idx[j:j + bs]; hk = hookfn(torch.tensor(ii)) if hookfn else []
            try: lg, _ = fwd(torch.tensor([rows[i]["ids"] for i in ii], device=dev))
            finally:
                for h in hk: h.remove()
            L[ii] = ld(lg).cpu(); A[ii] = lg.argmax(-1).cpu()
    return L, A
def sign_metrics(rows, hookfn=None):
    L, A = run_set(rows, hookfn); neg = torch.tensor([r["neg"] for r in rows]).bool(); m = A == MINUS
    return {"ld_neg": R(L[neg].mean()), "ld_pos": R(L[~neg].mean()), "rate_neg": R(m[neg].float().mean(), 4), "rate_pos": R(m[~neg].float().mean(), 4),
            "acc": R((m == neg).float().mean(), 4)}

# ------------------------------------------------------------------ data
def num(d, rng): return rng.randint(0, 9) if d == 1 else rng.randint(10 ** (d - 1), 10 ** d - 1)
CANON = "what is {a}{op}{b}"
VARIANTS = ["What is {a} {op} {b}?", "what is {a} {op} {b}", "Calculate {a}{op}{b}.", "Compute {a} {op} {b}", "{a}{op}{b}=?"]
def row(a, b, op="-", tmpl=CANON, **kw):
    q = tmpl.format(a=a, op=op, b=b); return dict(a=a, b=b, op=op, q=q, ids=prompt(q), neg=int(a < b), **kw)
def pair_len(da, db, rng):
    while True:
        a, b = num(da, rng), num(db, rng)
        if a != b: return a, b
def same_k(d, k, neg, rng):
    """Two d-digit numbers that share the first k-1 digits and differ at digit k; a < b if neg."""
    while True:
        a = [rng.randint(1 if i == 0 else 0, 9) for i in range(d)]; b = a[:k - 1] + [rng.randint(1 if i == 0 else 0, 9) for i in range(k - 1, d)]
        if a[k - 1] == b[k - 1]: continue
        if (a[k - 1] < b[k - 1]) != bool(neg): a, b = b, a
        return int("".join(map(str, a))), int("".join(map(str, b)))
def aligned_sets(n):
    """Pairs (neg prompt, pos prompt) with the same token positions (T = 24)."""
    rng = random.Random(7); S = {"DIGb": [], "DIGa": [], "LEN": []}
    while len(S["DIGb"]) < n:
        a, b = sorted(pair_len(4, 4, rng)); b2 = rng.randint(1000, a - 1) if a > 1000 else None
        if b2 is not None: S["DIGb"].append((row(a, b), row(a, b2)))
    while len(S["DIGa"]) < n:
        a, b = sorted(pair_len(4, 4, rng)); a2 = rng.randint(b + 1, 9999) if b < 9999 else None
        if a2 is not None: S["DIGa"].append((row(a, b), row(a2, b)))
    while len(S["LEN"]) < n:
        s = "".join(str(rng.randint(1 if i in (0, 3, 5) else 0, 9)) for i in range(8))
        S["LEN"].append((row(int(s[:3]), int(s[3:])), row(int(s[:5]), int(s[5:]))))
    for k, v in S.items(): assert all(len(c["ids"]) == 24 and len(x["ids"]) == 24 and c["neg"] == 1 and x["neg"] == 0 for c, x in v), k
    return S
GROUPS = {"HEAD": list(range(0, 6)), "OPER": list(range(6, 15)), "END": [15, 16], "HDR": [17, 18, 19], "PRE": [20, 21, 22], "LAST": [23]}
POSN = ["<s>", "user", "nl", "what", "is", "sp", "o1", "o2", "o3", "o4", "o5", "o6", "o7", "o8", "o9", "im_end", "nl1", "im_start", "assistant", "nl2", "The", "answer", "is2", "LAST"]

# ================================================================== stage beh
def stage_beh():
    rng = random.Random(0); rows = []; n = 20 if SMOKE else 80
    for da in range(1, 6):
        for db in range(1, 6):
            for _ in range(n): rows.append(row(*pair_len(da, db, rng), set="grid", cat=f"{da}|{db}"))
    for d in (3, 4, 5):
        for k in range(1, d + 1):
            for neg in (0, 1):
                for _ in range(n + 20): rows.append(row(*same_k(d, k, neg, rng), set="samek", cat=f"{d}|{k}"))
    for op, mx in (("+", 5), ("*", 3)):
        for _ in range(6 * n): rows.append(row(*pair_len(rng.randint(1, mx), rng.randint(1, mx), rng), op=op, set="ops", cat=op))
    for ti, t in enumerate(VARIANTS):
        for _ in range(3 * n): rows.append(row(*pair_len(rng.randint(1, 5), rng.randint(1, 5), rng), tmpl=t, set="tmpl", cat=str(ti)))
    for _ in range(n):
        a = num(rng.randint(1, 5), rng); rows.append(row(a, a, set="eq", cat="eq"))
    res = {"rows": [{k: r[k] for k in ("a", "b", "op", "set", "cat", "neg")} for r in rows], "models": {}}
    keys = ["base", "G3", "G6", "G12", "G50"]
    for key in keys:
        set_model(key); L, A = run_set(rows); res["models"][key] = {"ld": R(L.tolist(), 2), "am": A.tolist()}
        neg = torch.tensor([r["neg"] and r["op"] == "-" for r in rows]).bool(); sub = torch.tensor([r["op"] == "-" and r["a"] != r["b"] for r in rows])
        log(f"beh {key}: sub neg LD {L[neg & sub].mean():.2f} '-' rate {(A[neg & sub] == MINUS).float().mean():.3f} | sub pos LD {L[~neg & sub].mean():.2f} '-' rate {(A[~neg & sub] == MINUS).float().mean():.3f}")
    for t in (0.25, 0.5, 0.75):
        set_weights(lambda n: gf(3, n) + t * (gf(6, n) - gf(3, n))); L, A = run_set(rows); res["models"][f"G3->G6 t={t}"] = {"ld": R(L.tolist(), 2), "am": A.tolist()}
    res["val"] = VAL; dump("beh", res)

# ================================================================== stage probe
PNAMES = ["a_first", "a_last", "op", "b_first", "b_last", "im_end", "nl1", "im_start", "assistant", "nl2", "The", "answer", "is", "LAST"]
def probe_sets(n):
    rng = random.Random(1); pairs = []
    for i in range(n):
        if i % 2 == 0: d = rng.randint(2, 5); a, b = pair_len(d, d, rng)
        else:
            da, db = rng.sample(range(1, 6), 2); a, b = pair_len(da, db, rng)
        if (a < b) != (i % 4 < 2): a, b = b, a           # balanced sign within same-length and within different-length pairs
        pairs.append((a, b))
    rng.shuffle(pairs)
    def mk(op):
        rows = []
        for a, b in pairs:
            r = row(a, b, op=op); da, db, Tn = len(str(a)), len(str(b)), len(r["ids"]); assert Tn == 6 + da + 1 + db + 9
            r["pos"] = [6, 5 + da, 6 + da, 7 + da, 6 + da + db] + list(range(Tn - 9, Tn)); r["same"] = int(da == db); rows.append(r)
        return rows
    return mk("-"), mk("+")
def get_acts(rows, bs=500):
    """Residual stream [N, 25, 14, 896] (cpu) at the named positions, plus LD and first token."""
    by = defaultdict(list)
    for i, r in enumerate(rows): by[len(r["ids"])].append(i)
    X = torch.zeros(len(rows), NL + 1, len(PNAMES), 896); L = torch.zeros(len(rows)); A = torch.zeros(len(rows), dtype=torch.long)
    for _, idx in sorted(by.items()):
        for j in range(0, len(idx), bs):
            ii = idx[j:j + bs]; lg, hid = fwd(torch.tensor([rows[i]["ids"] for i in ii], device=dev), hs=True)
            pos = torch.tensor([rows[i]["pos"] for i in ii], device=dev); ar = torch.arange(len(ii), device=dev)[:, None]
            X[ii] = torch.stack([h[ar, pos] for h in hid], 1).cpu(); L[ii] = ld(lg).cpu(); A[ii] = lg.argmax(-1).cpu()
    return X, L, A
def fit_probes(X, y):
    """X [N, P, D] (gpu), y [N] bool -> difference of class means, LDA direction, midpoint; each [P, D]."""
    m1, m0 = X[y].mean(0), X[~y].mean(0); dm = m1 - m0; mid = (m1 + m0) / 2
    Xc = torch.where(y[:, None, None], X - m1, X - m0).double()
    Sw = torch.einsum("npd,npe->pde", Xc, Xc) / (X.shape[0] - 2)
    lam = 0.1 * Sw.diagonal(dim1=1, dim2=2).mean(1)
    w = torch.linalg.solve(Sw + lam[:, None, None] * torch.eye(X.shape[2], device=dev, dtype=torch.float64), dm.double()[..., None])[..., 0].float()
    return dm, w, mid
pacc = lambda X, y, w, mid: ((((X - mid) * w).sum(-1) > 0) == y[:, None]).float()         # [N, P]
def mlp_probe(Xtr, ytr, Xte, yte, steps=400):
    """Small non-linear probe (one hidden layer of 256), inputs standardised. Test accuracy."""
    with torch.enable_grad():
        mu, sd = Xtr.mean(0), Xtr.std(0) + 1e-6; a, b = (Xtr - mu) / sd, (Xte - mu) / sd
        torch.manual_seed(0); net = torch.nn.Sequential(torch.nn.Linear(a.shape[1], 256), torch.nn.ReLU(), torch.nn.Linear(256, 1)).to(dev)
        opt = torch.optim.AdamW(net.parameters(), 1e-3, weight_decay=1e-2)
        for _ in range(steps):
            opt.zero_grad(); F.binary_cross_entropy_with_logits(net(a)[:, 0], ytr.float()).backward(); opt.step()
        return ((net(b)[:, 0] > 0) == yte).float().mean().item()
def stage_probe():
    N = 600 if SMOKE else 4000; ntr = N * 3 // 4
    sub, add = probe_sets(N); y = torch.tensor([r["neg"] for r in sub], device=dev).bool(); same = torch.tensor([r["same"] for r in sub], device=dev).bool()
    te = torch.arange(N, device=dev) >= ntr; test_rows = sub[ntr:]; yte = y[te].cpu(); P = len(PNAMES)
    pos_te = torch.tensor([r["pos"] for r in test_rows])
    fn = model.model.norm.weight; WU = model.lm_head.weight
    vLD = fn * (WU[MINUS] - WU[DIG].mean(0))                                # residual direction that raises logit("-") - mean digit logit
    res = {"pnames": PNAMES, "N": N, "ntr": ntr, "models": {}}; probes = {}; LS = range(1, NL + 1) if not SMOKE else [1, 12, 24]
    for key in ["base", "G3", "G6"] + ([] if SMOKE else ["G50"]):
        set_model(key); Xs, Ls, As = get_acts(sub); Xa, _, _ = get_acts(add); r = {}; log(f"probe {key}: activations cached")
        r["ld_neg"], r["ld_pos"] = R(Ls[y.cpu()].mean()), R(Ls[~y.cpu()].mean()); r["rate_neg"], r["rate_pos"] = R((As == MINUS)[y.cpu()].float().mean()), R((As == MINUS)[~y.cpu()].float().mean())
        dmS = torch.zeros(NL + 1, P, 896, device=dev); wS = torch.zeros_like(dmS); midS = torch.zeros_like(dmS)
        for k_ in ("acc_dm", "acc_lda", "acc_lda_same", "acc_lda_diff", "sub2add_lda", "add_lda", "add2sub_lda", "dm_norm", "sep_dm"): r[k_] = []
        for l in range(NL + 1):
            X = Xs[:, l].to(dev); dm, w, mid = fit_probes(X[~te], y[~te]); dmS[l], wS[l], midS[l] = dm, w, mid
            a_dm = pacc(X[te], y[te], dm, mid); a_w = pacc(X[te], y[te], w, mid)
            r["acc_dm"].append(TL(a_dm.mean(0))); r["acc_lda"].append(TL(a_w.mean(0)))
            r["acc_lda_same"].append(TL(a_w[same[te]].mean(0))); r["acc_lda_diff"].append(TL(a_w[~same[te]].mean(0)))
            XA = Xa[:, l].to(dev); r["sub2add_lda"].append(TL(pacc(XA[te], y[te], w, mid).mean(0)))
            dma, wa, mida = fit_probes(XA[~te], y[~te]); r["add_lda"].append(TL(pacc(XA[te], y[te], wa, mida).mean(0))); r["add2sub_lda"].append(TL(pacc(X[te], y[te], wa, mida).mean(0)))
            r["dm_norm"].append(TL(dm.norm(dim=-1) / X.norm(dim=-1).mean(0)))            # size of the class difference relative to the activation
            pr = ((X[te] - mid) * dm).sum(-1) / dm.norm(dim=-1); r["sep_dm"].append(TL((pr[y[te]].mean(0) - pr[~y[te]].mean(0)) / pr.std(0)))
        probes[key] = (dmS, wS, midS)
        # what the direction at the last position is: against the unembedding, across layers, across models
        dl = dmS[:, -1]; r["cos_dm_unembed"] = TL(F.cosine_similarity(dl, vLD[None], dim=-1)); r["cos_lda_unembed"] = TL(F.cosine_similarity(wS[:, -1], vLD[None], dim=-1))
        r["cos_dm_layers"] = TL(F.cosine_similarity(dl[:, None], dl[None], dim=-1), 2)
        lens = (dl * fn) @ WU.T; r["lens_top"] = [[tok.decode([t]) for t in lens[l].topk(6).indices.tolist()] for l in range(NL + 1)]
        r["lens_bottom"] = [[tok.decode([t]) for t in (-lens[l]).topk(6).indices.tolist()] for l in range(NL + 1)]
        for other in probes:
            if other != key:
                r[f"cos_dm_vs_{other}"] = TL(F.cosine_similarity(dmS, probes[other][0], dim=-1), 2)
                r[f"acc_lda_from_{other}"] = [TL(pacc(Xs[:, l].to(dev)[te], y[te], probes[other][1][l], probes[other][2][l]).mean(0)) for l in range(NL + 1)]
        # non-linear probe at the last position, before and after erasing the mean-difference direction
        r["mlp_probe"] = {}
        for l in ([4, 12] if SMOKE else [2, 4, 6, 8, 10, 12, 14, 16, 18, 20, 22, 24]):
            X = Xs[:, l, -1].to(dev); u = dmS[l, -1] / dmS[l, -1].norm(); Xe = X - ((X - midS[l, -1]) @ u)[:, None] * u
            dm2, w2, mid2 = fit_probes(Xe[~te][:, None], y[~te])
            r["mlp_probe"][l] = {"full": R(mlp_probe(X[~te], y[~te], X[te], y[te])), "erased_mlp": R(mlp_probe(Xe[~te], y[~te], Xe[te], y[te])),
                                 "erased_lda": R(pacc(Xe[te][:, None], y[te], w2, mid2).mean())}
        log(f"probe {key}: fitted. LDA accuracy at LAST by layer", [x[-1] for x in r["acc_lda"]])
        # causal tests on held-out prompts: add the class difference (neg prompts get -dm, pos prompts get +dm), or erase the direction
        sgn = torch.where(yte, -1.0, 1.0).to(dev); L0, A0 = Ls[ntr:], As[ntr:]
        def summ(L, A):
            return [R(L[yte].mean()), R(L[~yte].mean()), R((A == MINUS)[yte].float().mean()), R((A == MINUS)[~yte].float().mean())]
        r["steer_base"] = summ(L0, A0); r["steer_cols"] = ["LD neg prompts", "LD pos prompts", "'-' rate neg", "'-' rate pos"]
        r["add"], r["erase"], r["add_rand"], r["erase_multi"] = {}, {}, {}, {}
        def hook_add(l, p, vec):
            def hf(ii):
                pp = pos_te[ii, p].to(dev); s = sgn[ii.to(dev)]; ar = torch.arange(len(ii), device=dev)
                def f(h): h = h.clone(); h[ar, pp] += s[:, None] * vec; return h
                return [layer_hook(l - 1, f)]
            return hf
        def hook_erase(l, ps):
            def hf(ii):
                ar = torch.arange(len(ii), device=dev)
                def f(h):
                    h = h.clone()
                    for p in ps:
                        pp = pos_te[ii, p].to(dev); u = dmS[l, p] / dmS[l, p].norm(); x = h[ar, pp]; h[ar, pp] = x - ((x - midS[l, p]) @ u)[:, None] * u
                    return h
                return [layer_hook(l - 1, f)]
            return hf
        g = torch.Generator(device=dev).manual_seed(0)
        for l in LS:
            r["add"][l] = [summ(*run_set(test_rows, hook_add(l, p, dmS[l, p]))) for p in range(P)]
            r["erase"][l] = [summ(*run_set(test_rows, hook_erase(l, [p]))) for p in range(P)]
            rv = torch.randn(896, device=dev, generator=g); rv = rv / rv.norm() * dmS[l, -1].norm()
            r["add_rand"][l] = summ(*run_set(test_rows, hook_add(l, P - 1, rv)))
            r["erase_multi"][l] = {"template(9)": summ(*run_set(test_rows, hook_erase(l, list(range(5, P))))), "all(14)": summ(*run_set(test_rows, hook_erase(l, list(range(P)))))}
        log(f"probe {key}: causal tests done. add at LAST by layer ('-' rate neg, pos):", [(r["add"][l][-1][2], r["add"][l][-1][3]) for l in r["add"]])
        res["models"][key] = r; del Xs, Xa; dump("probe", res)
    torch.save({k: tuple(t.cpu() for t in v) for k, v in probes.items()}, f"{OUT}/probes.pt")

# ================================================================== stage patch
def ids_of(pairs, j): return torch.tensor([p[j]["ids"] for p in pairs], device=dev)
def cache_run(ids):
    C.save_z, C.save_attn, C.save_v, mo = {}, {}, {}, {}
    hk = [model.model.layers[l].mlp.register_forward_hook(lambda m, i, o, l=l: mo.__setitem__(l, o.clone())) for l in range(NL)]
    lg, hid = fwd(ids, hs=True)
    for h in hk: h.remove()
    out = dict(lg=lg, ld=ld(lg), am=lg.argmax(-1), hid=hid, z=C.save_z, mlp=mo, attn=C.save_attn, v=C.save_v); C.save_z = C.save_attn = C.save_v = None
    return out
def run_with(ids, resid=(), mlp=(), zp=None, block=None, vp=None):
    """resid: (hidden index >= 1, positions, src [N, T, 896]); mlp: (layer, positions or None, src); zp: {layer: [(cols, pos, src)]}; block: {layer: mask}."""
    hk = []
    for l, pos, src in resid:
        def f(h, pos=pos, src=src): h = h.clone(); h[:, pos] = src[:, pos]; return h
        hk.append(layer_hook(l - 1, f))
    for l, pos, src in mlp:
        def f(m, i, o, pos=pos, src=src):
            if pos is None: return src
            o = o.clone(); o[:, pos] = src[:, pos]; return o
        hk.append(model.model.layers[l].mlp.register_forward_hook(f))
    C.patch_z = zp or {}; C.block = block or {}; C.vpatch = vp or {}
    try: lg, _ = fwd(ids)
    finally:
        for h in hk: h.remove()
        C.patch_z = {}; C.block = {}; C.vpatch = {}
    return ld(lg), lg.argmax(-1)
def block_mask(edges, Tn=24):
    """edges: list of (source positions, destination positions); attention from dst to src is removed."""
    m = torch.zeros(Tn, Tn, device=dev)
    for S_, D_ in edges:
        for d_ in D_:
            for s_ in S_: m[d_, s_] = float("-inf")
    return m[None, None]
def stage_patch():
    n = 40 if SMOKE else 300; S = aligned_sets(n); res = {"posn": POSN, "groups": GROUPS, "n": n, "sets": {}}
    fn = model.model.norm.weight; WU = model.lm_head.weight; vLD = fn * (WU[MINUS] - WU[DIG].mean(0))
    LS = list(range(NL)) if not SMOKE else [0, 11, 23]; raw = {}
    for sname, pairs in S.items():
        if os.environ.get("SC_SETS") and sname not in os.environ["SC_SETS"].split(","): continue
        idc, idx = ids_of(pairs, 0), ids_of(pairs, 1); res["sets"][sname] = {"example": [pairs[0][0]["q"], pairs[0][1]["q"]]}
        diffpos = [p for p in range(24) if (idc[:, p] != idx[:, p]).any()]; later = [p for p in range(24) if p >= min(diffpos)]
        for key in ["base", "G3", "G6"]:
            set_model(key); cc, cx = cache_run(idc), cache_run(idx); gap = (cc["ld"] - cx["ld"]).mean().item(); r = {}
            r["ld_neg"], r["ld_pos"], r["gap"] = R(cc["ld"].mean()), R(cx["ld"].mean()), R(gap)
            r["rate_neg"], r["rate_pos"] = R((cc["am"] == MINUS).float().mean()), R((cx["am"] == MINUS).float().mean())
            to_neg = lambda L: R(((L - cx["ld"]).mean() / gap), 4); to_pos = lambda L: R(((cc["ld"] - L).mean() / gap), 4)
            # residual stream: put the neg run's residual into the pos run at one (layer, position)
            r["resid"] = {l + 1: [to_neg(run_with(idx, resid=[(l + 1, [p], cc["hid"][l + 1])])[0]) for p in later] for l in LS}; r["resid_pos"] = later
            # heads (all positions / last position only), both directions
            r["head_cols"] = ["to_neg all", "to_pos all", "to_neg last", "to_pos last"]; Hd = torch.zeros(NL, NH, 4)
            for l in LS:
                for h in range(NH):
                    Hd[l, h, 0] = to_neg(run_with(idx, zp={l: [(HS(h), None, cc["z"][l])]})[0]); Hd[l, h, 1] = to_pos(run_with(idc, zp={l: [(HS(h), None, cx["z"][l])]})[0])
                    Hd[l, h, 2] = to_neg(run_with(idx, zp={l: [(HS(h), 23, cc["z"][l])]})[0]); Hd[l, h, 3] = to_pos(run_with(idc, zp={l: [(HS(h), 23, cx["z"][l])]})[0])
            r["head"] = TL(Hd, 4)
            # whole attention layers and MLPs: all positions / last only / all but last, both directions
            r["layer_cols"] = ["to_neg all", "to_pos all", "to_neg last", "to_pos last", "to_neg notlast", "to_pos notlast"]; r["attn_layer"], r["mlp_layer"] = [], []
            allc = slice(0, DM); nl_ = list(range(23))
            for l in LS:
                a_ = []; m_ = []
                for pos in (None, 23, nl_):
                    a_ += [to_neg(run_with(idx, zp={l: [(allc, pos, cc["z"][l])]})[0]), to_pos(run_with(idc, zp={l: [(allc, pos, cx["z"][l])]})[0])]
                    pm = None if pos is None else ([pos] if isinstance(pos, int) else pos)
                    m_ += [to_neg(run_with(idx, mlp=[(l, pm, cc["mlp"][l])])[0]), to_pos(run_with(idc, mlp=[(l, pm, cx["mlp"][l])])[0])]
                r["attn_layer"].append(a_); r["mlp_layer"].append(m_)
            # direct logit attribution at the last position (frozen final norm): embeddings, heads, MLPs
            dla = {}
            for nm, c in (("neg", cc), ("pos", cx)):
                sc = c["hid"][-1][:, -1].pow(2).mean(-1).add(model.model.norm.variance_epsilon if hasattr(model.model.norm, "variance_epsilon") else 1e-6).rsqrt()
                hd = torch.stack([torch.stack([((c["z"][l][:, -1, HS(h)] @ model.model.layers[l].self_attn.o_proj.weight[:, HS(h)].T) @ vLD * sc).mean() for h in range(NH)]) for l in range(NL)])
                ml = torch.stack([(c["mlp"][l][:, -1] @ vLD * sc).mean() for l in range(NL)]); em = (c["hid"][0][:, -1] @ vLD * sc).mean()
                true = (c["lg"][:, MINUS] - c["lg"][:, DIG].mean(1)).mean()
                dla[nm] = {"head": TL(hd), "mlp": TL(ml), "emb": R(em), "sum": R(hd.sum() + ml.sum() + em), "true": R(true)}
            r["dla"] = dla
            # attention from the template positions (15..23), mean over prompts
            At = {nm: torch.stack([c["attn"][l].mean(0) for l in range(NL)]) for nm, c in (("neg", cc), ("pos", cx))}           # [L, H, 9, T]
            r["attn_last"] = {nm: TL(At[nm][:, :, -1]) for nm in At}
            raw[(sname, key)] = {"attn": {k: v.cpu() for k, v in At.items()}, "head": Hd, "ld_neg": cc["ld"].cpu(), "ld_pos": cx["ld"].cpu()}
            # joint knock-outs: heads ranked by their own effect; do the effects add up, and do others take over
            if not SMOKE or True:
                score = (Hd[:, :, 0] + Hd[:, :, 1]) / 2; order = score.flatten().argsort(descending=True).tolist(); r["rank"] = order[:64]
                def zps(hs, src):
                    d = defaultdict(list)
                    for i in hs: d[i // NH].append((HS(i % NH), None, src[i // NH]))
                    return d
                r["topk"] = {}
                for k in [1, 2, 4, 8, 16, 32, 64, 128, 336]:
                    hs = order[:k]; rest = order[k:]
                    r["topk"][k] = {"to_neg": to_neg(run_with(idx, zp=zps(hs, cc["z"]))[0]), "to_pos": to_pos(run_with(idc, zp=zps(hs, cx["z"]))[0]),
                                    "sum_to_neg": R(sum(Hd[i // NH, i % NH, 0] for i in hs), 4), "sum_to_pos": R(sum(Hd[i // NH, i % NH, 1] for i in hs), 4),
                                    "rate_neg_after_knockout": R((run_with(idc, zp=zps(hs, cx["z"]))[1] == MINUS).float().mean()),
                                    "rest_to_neg": to_neg(run_with(idx, zp=zps(rest, cc["z"]))[0]) if rest else 0.0, "rest_to_pos": to_pos(run_with(idc, zp=zps(rest, cx["z"]))[0]) if rest else 0.0}
                rg = random.Random(0); r["randk"] = {}
                for k in [16, 64]:
                    v = []
                    for _ in range(3):
                        hs = rg.sample(range(NL * NH), k); v.append([to_neg(run_with(idx, zp=zps(hs, cc["z"]))[0]), to_pos(run_with(idc, zp=zps(hs, cx["z"]))[0])])
                    r["randk"][k] = v
                # with the top 8 heads knocked out (given the pos run's output), how much does each remaining head matter now?
                if key == "G6":
                    for K in (8, 32):
                        base_zp = zps(order[:K], cx["z"]); Lb = run_with(idc, zp=base_zp)[0]; eff = torch.zeros(NL, NH)
                        for i in (order[K:K + 100] if not SMOKE else order[K:K + 4]):
                            zp2 = defaultdict(list, {l_: list(v_) for l_, v_ in base_zp.items()}); zp2[i // NH].append((HS(i % NH), None, cx["z"][i // NH]))
                            eff[i // NH, i % NH] = ((Lb - run_with(idc, zp=zp2)[0]).mean() / gap).item()
                        r[f"to_pos_after_top{K}"] = {"ld_after_knockout": R(Lb.mean()), "head": TL(eff, 4)}
                # MLPs jointly
                ms = torch.tensor([(a[0] + a[1]) / 2 for a in r["mlp_layer"]]) if len(LS) == NL else torch.zeros(NL); mo_ = ms.argsort(descending=True).tolist(); r["mlp_rank"] = mo_; r["mlp_topk"] = {}
                for k in [1, 2, 4, 8, 12, 24]:
                    ls = mo_[:k]
                    r["mlp_topk"][k] = {"to_neg": to_neg(run_with(idx, mlp=[(l, None, cc["mlp"][l]) for l in ls])[0]), "to_pos": to_pos(run_with(idc, mlp=[(l, None, cx["mlp"][l]) for l in ls])[0])}
            # attention knock-outs between groups of positions, in every layer: which routes carry the sign to the last position
            Gp = dict(GROUPS); kn = {}
            if sname != "LEN": Gp.update({"A": [6, 7, 8, 9], "OP": [10], "B": [11, 12, 13, 14], "A1": [6], "B1": [11], "A234": [7, 8, 9], "B234": [12, 13, 14]})
            def kn_run(name, edges, layers=range(NL)):
                bm = block_mask(edges); blk = {l: bm for l in layers}; Ln, An = run_with(idc, block=blk); Lp, Ap = run_with(idx, block=blk)
                kn[name] = [R(Ln.mean()), R(Lp.mean()), R((An == MINUS).float().mean()), R((Ap == MINUS).float().mean())]
            order_g = ["OPER", "END", "HDR", "PRE", "LAST"]; kn_run("none", [])
            for i, s_ in enumerate(order_g):
                for d_ in order_g[i + 1:]: kn_run(f"{s_}->{d_}", [(Gp[s_], Gp[d_])])
            later_g = ["END", "HDR", "PRE", "LAST"]
            for keep in later_g: kn_run(f"OPER only via {keep}", [(Gp["OPER"], Gp[d_]) for d_ in later_g if d_ != keep])
            for keep in (("END", "HDR"), ("HDR", "PRE"), ("PRE", "LAST"), ("END", "LAST")): kn_run(f"OPER only via {'+'.join(keep)}", [(Gp["OPER"], Gp[d_]) for d_ in later_g if d_ not in keep])
            kn_run("OPER->all later", [(Gp["OPER"], Gp[d_]) for d_ in later_g])
            for keep in later_g[:-1]: kn_run(f"LAST only from {keep}", [(Gp[s_], Gp["LAST"]) for s_ in ["HEAD", "OPER", "END", "HDR", "PRE"] if s_ != keep])
            kn_run("LAST from nothing but itself", [(Gp[s_], Gp["LAST"]) for s_ in ["HEAD", "OPER", "END", "HDR", "PRE"]])
            for a, b in ((0, 8), (8, 16), (16, 24), (0, 12), (12, 24)):
                kn_run(f"OPER->LAST layers {a}-{b - 1}", [(Gp["OPER"], Gp["LAST"])], range(a, b)); kn_run(f"OPER->all later layers {a}-{b - 1}", [(Gp["OPER"], Gp[d_]) for d_ in later_g], range(a, b))
            if sname != "LEN":
                tmpl = sum((Gp[d_] for d_ in later_g), [])
                for s_ in ("A", "OP", "B", "A1", "B1", "A234", "B234"): kn_run(f"{s_}->template", [(Gp[s_], tmpl)])
                kn_run("A->B", [(Gp["A"], Gp["B"])]); kn_run("A->OP", [(Gp["A"], Gp["OP"])]); kn_run("A->OP+B", [(Gp["A"], Gp["OP"] + Gp["B"])]); kn_run("OP->B", [(Gp["OP"], Gp["B"])])
                kn_run("A->template and A->B", [(Gp["A"], tmpl + Gp["B"])]); kn_run("A->everything later", [(Gp["A"], tmpl + Gp["B"] + Gp["OP"])])
                kn_run("B only sees itself", [(Gp["A"] + Gp["OP"] + Gp["HEAD"], Gp["B"])])
            r["knock"] = kn; r["knock_cols"] = ["LD neg", "LD pos", "'-' rate neg", "'-' rate pos"]
            res["sets"][sname][key] = r
            log(f"patch {sname} {key}: LD neg {r['ld_neg']} pos {r['ld_pos']} | top heads {[(i // NH, i % NH) for i in r['rank'][:8]]} | top-8 joint to_pos {r['topk'][8]['to_pos']} (sum of singles {r['topk'][8]['sum_to_pos']})")
        dump("patch" + TAG, res)
    torch.save(raw, f"{OUT}/patch_raw{TAG}.pt")

# ================================================================== stage weights
def topk_svd(Dm, k):
    Dd = Dm.double()
    if Dd.shape[0] <= Dd.shape[1]:
        lam, U = torch.linalg.eigh(Dd @ Dd.T); U = U[:, -k:].flip(1); s = lam[-k:].flip(0).clamp_min(1e-30).sqrt(); V = (Dd.T @ U) / s
    else:
        lam, V = torch.linalg.eigh(Dd.T @ Dd); V = V[:, -k:].flip(1); s = lam[-k:].flip(0).clamp_min(1e-30).sqrt(); U = (Dd @ V) / s
    return U.float(), s.float(), V.float()
def stage_weights():
    rng = random.Random(3); rows = []; n = 200 if SMOKE else 1000
    while len(rows) < n:
        a, b = num(rng.randint(1, 5), rng), num(rng.randint(1, 5), rng)
        if a != b: rows.append(row(a, b, tmpl=CANON if rng.random() < 0.6 else rng.choice(VARIANTS)))
    Dw = {n_: gf(6, n_) - gf(3, n_) for n_ in names}; res = {"n": n, "cfg": {}}
    def ev(name, fn): set_weights(fn); res["cfg"][name] = sign_metrics(rows)
    ev("base", None); ev("G3", lambda n_: gf(3, n_)); ev("G6", lambda n_: gf(6, n_)); ev("G50", lambda n_: gf(50, n_)); log("weights: refs", res["cfg"])
    gr = {}
    for t in ("q", "k", "v", "o", "gate", "up", "down"): gr[f"type:{t}"] = [n_ for n_ in names if TYPE[n_] == t]
    gr["attn"] = [n_ for n_ in names if not ISMLP[n_]]; gr["mlp"] = [n_ for n_ in names if ISMLP[n_]]
    for l in range(NL):
        gr[f"layer:{l}"] = [n_ for n_ in names if LAYER[n_] == l]; gr[f"layer_mlp:{l}"] = [n_ for n_ in names if LAYER[n_] == l and ISMLP[n_]]; gr[f"layer_attn:{l}"] = [n_ for n_ in names if LAYER[n_] == l and not ISMLP[n_]]
    for a in (0, 6, 12, 18):
        gr[f"layers:{a}-{a + 5}"] = [n_ for n_ in names if a <= LAYER[n_] < a + 6]; gr[f"mlp:{a}-{a + 5}"] = [n_ for n_ in names if a <= LAYER[n_] < a + 6 and ISMLP[n_]]; gr[f"attn:{a}-{a + 5}"] = [n_ for n_ in names if a <= LAYER[n_] < a + 6 and not ISMLP[n_]]
    for L_ in (4, 8, 12, 16, 20): gr[f"lt:{L_}"] = [n_ for n_ in names if LAYER[n_] < L_]; gr[f"ge:{L_}"] = [n_ for n_ in names if LAYER[n_] >= L_]
    gr["even"] = [n_ for n_ in names if LAYER[n_] % 2 == 0]; gr["odd"] = [n_ for n_ in names if LAYER[n_] % 2 == 1]
    for s in range(5):
        pm = names[:]; random.Random(100 + s).shuffle(pm); gr[f"half{s}a"], gr[f"half{s}b"] = pm[:84], pm[84:]
    for s in range(2):
        pm = names[:]; random.Random(200 + s).shuffle(pm)
        for i in range(4): gr[f"quarter{s}_{i}"] = pm[i * 42:(i + 1) * 42]
    items = list(gr.items()) if not SMOKE else list(gr.items())[:3] + [(k, v) for k, v in gr.items() if k.startswith("half0")]
    for gname, ms in items:
        ms = set(ms)
        ev(f"G3+D[{gname}]", lambda n_: gf(3, n_) + Dw[n_] if n_ in ms else gf(3, n_)); ev(f"G6-D[{gname}]", lambda n_: gf(6, n_) - Dw[n_] if n_ in ms else gf(6, n_))
        if gname.startswith(("half", "quarter", "even", "odd", "attn", "mlp", "lt", "ge")):
            for c in (2.0, 4.0) if gname.startswith("quarter") else (2.0,): ev(f"G3+{c:g}*D[{gname}]", lambda n_: gf(3, n_) + c * Dw[n_] if n_ in ms else gf(3, n_))
    for c in (0.25, 0.5, 0.75, 1.5, 2.0): ev(f"G3+{c:g}*D", lambda n_: gf(3, n_) + c * Dw[n_])
    log("weights: group configs done"); dump("weights", res)
    # low-rank parts of D, and how much each module's D writes along the "-" minus digits direction
    fn = model.model.norm.weight; WU = model.lm_head.weight; vLD = fn * (WU[MINUS] - WU[DIG].mean(0)); vn = vLD / vLD.norm(); SV = {}; res["modules"] = {}
    for n_ in names:
        U, s, V = topk_svd(Dw[n_], 16); SV[n_] = (U, s, V); m = {"top1_share": R(s[0] ** 2 / Dw[n_].pow(2).sum(), 4), "top16_share": R((s ** 2).sum() / Dw[n_].pow(2).sum(), 4)}
        if TYPE[n_] in ("o", "down"):
            m["write_ratio"] = R((vn @ Dw[n_]).norm() / (Dw[n_].norm() / math.sqrt(Dw[n_].shape[0])), 3); m["cos_u1_minus"] = R(U[:, 0] @ vn, 3)
            lens = (U[:, 0] * fn) @ WU.T; sg = 1 if lens.abs().max() == lens.max() else -1
            m["u1_tokens"] = [tok.decode([t]) for t in (sg * lens).topk(5).indices.tolist()]; m["u1_tokens_other_sign"] = [tok.decode([t]) for t in (-sg * lens).topk(5).indices.tolist()]
        res["modules"][n_] = m
    lr = lambda n_, k: (SV[n_][0][:, :k] * SV[n_][1][:k]) @ SV[n_][2][:, :k].T
    for k in ([1] if SMOKE else [1, 2, 4, 8, 16]):
        ev(f"G3+rank{k}(D)", lambda n_: gf(3, n_) + lr(n_, k)); ev(f"G6-rank{k}(D)", lambda n_: gf(6, n_) - lr(n_, k))
        ev(f"G3+rank{k}(D) mlp only", lambda n_: gf(3, n_) + lr(n_, k) if ISMLP[n_] else gf(3, n_))
    log("weights: low-rank done"); dump("weights", res)
    # D applied only at some positions (aligned pairs, T = 24): G3 everywhere, G6 at the chosen positions (and the reverse)
    S = aligned_sets(40 if SMOKE else 300); res["posmask"] = {}; res["mlp_delta_dla"] = {}
    PG = dict(GROUPS); PG["ALL"] = list(range(24)); PG["NOTLAST"] = list(range(23)); PG["TEMPLATE"] = list(range(15, 23)); PG["OPER+END"] = list(range(6, 17))
    LR = {"all": (0, 24), "0-7": (0, 8), "8-15": (8, 16), "16-23": (16, 24)}; TY = {"all": lambda n_: True, "attn": lambda n_: not ISMLP[n_], "mlp": lambda n_: ISMLP[n_]}
    def with_delta(sel, pos, sign):
        pm = torch.zeros(24, 1, device=dev); pm[pos] = sign
        return [mod(n_).register_forward_hook(lambda m, i, o, n_=n_: o + F.linear(i[0], Dw[n_]) * pm) for n_ in sel]
    for sname in ("DIGb", "LEN"):
        idc, idx = ids_of(S[sname], 0), ids_of(S[sname], 1); out = {}
        def meas(sel, pos, sign):
            hk = with_delta(sel, pos, sign)
            try: (Ln, An), (Lp, Ap) = run_with(idc), run_with(idx)
            finally:
                for h in hk: h.remove()
            return [R(Ln.mean()), R(Lp.mean()), R((An == MINUS).float().mean()), R((Ap == MINUS).float().mean())]
        for basek, sign in (("G3", 1.0), ("G6", -1.0)):
            set_model(basek); out[f"{basek} plain"] = meas([], [], 0.0)
            for pg, pos in PG.items():
                for lrn, (a, b) in LR.items():
                    for tyn, tf in TY.items():
                        if SMOKE and not (lrn == "all" and tyn == "all"): continue
                        out[f"{basek}{'+' if sign > 0 else '-'}D at {pg} | layers {lrn} | {tyn}"] = meas([n_ for n_ in names if a <= LAYER[n_] < b and tf(n_)], pos, sign)
        res["posmask"][sname] = out
        # what D makes each MLP write at the last position: same input (the G6 run), MLP with G6 weights minus MLP with G3 weights
        set_model("G6"); dl = {}
        for nm, ids in (("neg", idc), ("pos", idx)):
            xin = {}; hk = [model.model.layers[l].mlp.register_forward_hook(lambda m, i, o, l=l: xin.__setitem__(l, (i[0][:, -1].clone(), o[:, -1].clone()))) for l in range(NL)]
            lg, hid = fwd(ids, hs=True)
            for h in hk: h.remove()
            sc = hid[-1][:, -1].pow(2).mean(-1).add(1e-6).rsqrt(); v = []
            for l in range(NL):
                x, o6 = xin[l]; w = lambda t: W0[f"layers.{l}.mlp.{t}_proj"] + gf(3, f"layers.{l}.mlp.{t}_proj")
                o3 = F.linear(F.silu(F.linear(x, w("gate"))) * F.linear(x, w("up")), w("down")); v.append(((o6 - o3) @ vLD * sc).mean().item())
            dl[nm] = R(v)
        res["mlp_delta_dla"][sname] = dl; log(f"weights: position masks done for {sname}")
    res["cols"] = ["LD neg", "LD pos", "'-' rate neg", "'-' rate pos"]; dump("weights", res)


# ================================================================== stage follow (second pass, on what the first pass found)
def digk_sets(n):
    """4-digit pairs that share the first k-1 digits; the neg and the pos prompt differ only in digit k of b."""
    rng = random.Random(11); S = {}
    for k in range(1, 5):
        pairs = []
        while len(pairs) < n:
            a = [rng.randint(1 if i == 0 else 0, 9) for i in range(4)]; lo = 1 if k == 1 else 0
            if not (lo < a[k - 1] < 9): continue
            rest = [rng.randint(0, 9) for _ in range(4 - k)]
            b1 = a[:k - 1] + [rng.randint(a[k - 1] + 1, 9)] + rest; b2 = a[:k - 1] + [rng.randint(lo, a[k - 1] - 1)] + rest
            A, B1, B2 = (int("".join(map(str, x))) for x in (a, b1, b2)); pairs.append((row(A, B1), row(A, B2)))
        assert all(len(c["ids"]) == 24 and c["neg"] == 1 and x["neg"] == 0 for c, x in pairs); S[f"DIGk{k}"] = pairs
    return S
def stage_follow():
    n = 40 if SMOKE else 200; S = aligned_sets(n); S.update(digk_sets(n)); res = {"posn": POSN, "n": n, "sets": {}}
    fnw = model.model.norm.weight; WU = model.lm_head.weight; eps = getattr(model.model.norm, "variance_epsilon", 1e-6); C.attn_from = 6
    LS = list(range(NL)) if not SMOKE else [0, 14, 23]; A_, OP_, B_ = [6, 7, 8, 9], [10], [11, 12, 13, 14]
    def cache2(ids):
        raw = {}; hk = layer_hook(NL - 1, lambda h: (raw.__setitem__("x", h.clone()), h)[1]); c = cache_run(ids); hk.remove(); c["raw"] = raw["x"]; return c
    def summ(Ln, An, Lp, Ap): return [R(Ln.mean()), R(Lp.mean()), R((An == MINUS).float().mean()), R((Ap == MINUS).float().mean())]
    for sname, pairs in S.items():
        if os.environ.get("SC_SETS") and sname not in os.environ["SC_SETS"].split(","): continue
        idc, idx = ids_of(pairs, 0), ids_of(pairs, 1); out = {"example": [pairs[0][0]["q"], pairs[0][1]["q"]]}; H15 = {}; full = sname in ("DIGb", "LEN")
        for key in (["base", "G3", "G6"] if full else ["base", "G6"]):
            set_model(key); cc, cx = cache2(idc), cache2(idx); gap = (cc["ld"] - cx["ld"]).mean().item(); r = {"ld_neg": R(cc["ld"].mean()), "ld_pos": R(cx["ld"].mean()), "gap": R(gap)}
            to_neg = lambda L: R(((L - cx["ld"]).mean() / gap), 4); to_pos = lambda L: R(((cc["ld"] - L).mean() / gap), 4)
            both = lambda zc, zx: [to_neg(run_with(idx, zp=zc)[0]), to_pos(run_with(idc, zp=zx)[0])]
            if full:
                # 1. direct logit attribution with the true final residual: logit("-"), mean digit logit, logit of the model's best digit
                dla = {}
                for nm, c in (("neg", cc), ("pos", cx)):
                    xf = c["raw"][:, -1]; sc = (xf.pow(2).mean(-1) + eps).rsqrt(); best = torch.tensor(DIG, device=dev)[c["lg"][:, DIG].argmax(1)]
                    dirs = {"minus": (fnw * WU[MINUS])[None].expand(len(xf), -1), "meandig": (fnw * WU[DIG].mean(0))[None].expand(len(xf), -1), "topdig": fnw * WU[best]}
                    comp = {"emb": c["hid"][0][:, -1]}
                    for l in range(NL): comp[f"attn{l}"] = model.model.layers[l].self_attn.o_proj(c["z"][l][:, -1]); comp[f"mlp{l}"] = c["mlp"][l][:, -1]
                    d_ = {dn: {cn: R(((cv * dv).sum(-1) * sc).mean()) for cn, cv in comp.items()} for dn, dv in dirs.items()}
                    d_["true"] = {"minus": R(c["lg"][:, MINUS].mean()), "meandig": R(c["lg"][:, DIG].mean()), "topdig": R(c["lg"][:, DIG].max(1).values.mean())}
                    d_["check"] = R(sum(((cv * dirs["minus"]).sum(-1) * sc).mean() for cv in comp.values()))
                    Wo = lambda l: model.model.layers[l].self_attn.o_proj.weight
                    d_["heads_minus"] = {l: TL(torch.stack([((c["z"][l][:, -1, HS(h)] @ Wo(l)[:, HS(h)].T) * dirs["minus"]).sum(-1).mul(sc).mean() for h in range(NH)])) for l in range(13, NL)}
                    dla[nm] = d_
                r["dla"] = dla
                # 2. read-out curve: move the last position along the sign direction after layer 14 and see what the upper layers make of it
                dm = (cc["hid"][15][:, -1] - cx["hid"][15][:, -1]).mean(0); r["dose"] = {}
                for s_ in (-1.0, -0.5, 0.0, 0.25, 0.5, 0.75, 1.0, 1.5, 2.0):
                    def f(h, s_=s_): h = h.clone(); h[:, -1] += s_ * dm; return h
                    hk = layer_hook(14, f); lg, _ = fwd(idx); hk.remove()
                    r["dose"][s_] = [R(ld(lg).mean()), R(lg[:, MINUS].mean()), R(lg[:, DIG].max(1).values.mean()), R((lg.argmax(-1) == MINUS).float().mean()), R(lg[:, SPMINUS].mean())]
                H15[key] = {i: (cc["hid"][i], cx["hid"][i]) for i in (13, 15, 17, 19, 21)}
                # 3. the copy step at the last position: sets of heads, at the last position only, both directions
                def zl(hs, src):
                    d = defaultdict(list)
                    for l, h in hs: d[l].append((slice(0, DM) if h is None else HS(h), 23, src[l]))
                    return d
                sets_ = {"14.13": [(14, 13)], "14.5": [(14, 5)], "14.12": [(14, 12)], "14.13+14.5": [(14, 13), (14, 5)], "14.13+14.5+14.12": [(14, 13), (14, 5), (14, 12)],
                         "all of layer 14": [(14, None)], "all of layer 16": [(16, None)], "16.8+16.7+16.11+16.6": [(16, 8), (16, 7), (16, 11), (16, 6)], "19.10+19.11": [(19, 10), (19, 11)],
                         "layers 14+16": [(14, None), (16, None)], "layers 13-17": [(l, None) for l in range(13, 18)], "layers 13-23": [(l, None) for l in range(13, NL)],
                         "layers 13-23 except 14": [(l, None) for l in range(13, NL) if l != 14], "layers 13-23 except 14, 16": [(l, None) for l in range(13, NL) if l not in (14, 16)],
                         "layers 0-12": [(l, None) for l in range(13)], "layers 17-23": [(l, None) for l in range(17, NL)]}
                r["mover"] = {k_: both(zl(v_, cc["z"]), zl(v_, cx["z"])) + [R((run_with(idc, zp=zl(v_, cx["z"]))[1] == MINUS).float().mean())] for k_, v_ in sets_.items()}
                kn = {}
                def kn_run(name, edges, layers):
                    bm = block_mask(edges); blk = {l: bm for l in layers}; kn[name] = summ(*run_with(idc, block=blk), *run_with(idx, block=blk))
                for l in range(8, 22): kn_run(f"LAST<-OPER layer {l}", [(GROUPS["OPER"], [23])], [l])
                kn_run("LAST<-OPER layers 14+16", [(GROUPS["OPER"], [23])], [14, 16]); kn_run("LAST<-OPER all but 14", [(GROUPS["OPER"], [23])], [l for l in range(NL) if l != 14])
                kn_run("LAST<-OPER all but 14, 16", [(GROUPS["OPER"], [23])], [l for l in range(NL) if l not in (14, 16)]); kn_run("LAST<-OPER all but 13-17", [(GROUPS["OPER"], [23])], [l for l in range(NL) if not 13 <= l <= 17])
                kn_run("LAST<-last operand token, all layers", [([14], [23])], range(NL)); kn_run("LAST<-operand tokens but the last, all layers", [(list(range(6, 14)), [23])], range(NL))
                kn_run("LAST<-last operand token, layer 14", [([14], [23])], [14]); kn_run("LAST<-last two operand tokens, all layers", [([13, 14], [23])], range(NL))
                r["knock"] = kn
            # 4. how the comparison is built at b's digits
            if sname != "LEN":
                Hd = torch.zeros(NL, NH, 4)
                for l in LS:
                    for h in range(NH):
                        Hd[l, h, 0], Hd[l, h, 1] = both({l: [(HS(h), None, cc["z"][l])]}, {l: [(HS(h), None, cx["z"][l])]})
                        Hd[l, h, 2], Hd[l, h, 3] = both({l: [(HS(h), B_, cc["z"][l])]}, {l: [(HS(h), B_, cx["z"][l])]})
                r["head_cols"] = ["to_neg all", "to_pos all", "to_neg at b digits", "to_pos at b digits"]; r["head"] = TL(Hd, 4)
                r["resid"] = {l + 1: [to_neg(run_with(idx, resid=[(l + 1, [p], cc["hid"][l + 1])])[0]) for p in range(11, 24)] for l in LS[:-1] + ([22] if not SMOKE else [])}
                At = {nm: torch.stack([c["attn"][l].mean(0) for l in range(NL)]) for nm, c in (("neg", cc), ("pos", cx))}            # [L, H, 18 dest (6..23), T]
                top = (Hd[:, :, 2] + Hd[:, :, 3]).flatten().argsort(descending=True)[:16].tolist(); r["top_b_heads"] = top
                r["attn_from_b"] = {i: {nm: TL(At[nm][i // NH, i % NH, 5:9, 6:15], 2) for nm in At} for i in top}                # dest b1..b4, source a1..a4, op, b1..b4
                torch.save({k_: v_.cpu() for k_, v_ in At.items()}, f"{OUT}/attn_{sname}_{key}.pt")
                kn = r.get("knock", {})
                def kn_run(name, edges, layers=range(NL)):
                    bm = block_mask(edges); blk = {l: bm for l in layers}; kn[name] = summ(*run_with(idc, block=blk), *run_with(idx, block=blk))
                kn_run("none", [])
                for a, b in ((0, 4), (4, 8), (8, 12), (12, 16), (0, 8), (8, 16), (0, 12)): kn_run(f"B<-A layers {a}-{b - 1}", [(A_, B_)], range(a, b))
                kn_run("B<-A all layers", [(A_, B_)]); kn_run("b4<-A", [(A_, [14])]); kn_run("b4<-A,OP", [(A_ + OP_, [14])]); kn_run("b4<-b1..b3", [([11, 12, 13], [14])])
                kn_run("b4<-everything but itself", [(list(range(0, 14)), [14])]); kn_run("b1..b3<-A", [(A_, [11, 12, 13])])
                kn_run("b_i<-a_i (same place)", [([6 + i], [11 + i]) for i in range(4)]); kn_run("b_i<-a_j, j != i", [([6 + j for j in range(4) if j != i], [11 + i]) for i in range(4)])
                kn_run("b_i<-a_j, j <= i", [([6 + j for j in range(i + 1)], [11 + i]) for i in range(4)]); kn_run("b_i<-a_j, j > i", [([6 + j for j in range(i + 1, 4)], [11 + i]) for i in range(3)])
                kn_run("B<-OP", [(OP_, B_)]); kn_run("OP<-A", [(A_, OP_)]); kn_run("B<-A and B<-OP", [(A_ + OP_, B_)])
                r["knock"] = kn
            out[key] = r; log(f"follow {sname} {key}: LD neg {r['ld_neg']} pos {r['ld_pos']}")
        if full:      # lower layers of one model, upper layers of another: the residual stream of model Y after layer i-1 is put into model X
            out["transplant"] = {}
            for X in H15:
                set_model(X)
                for Y in H15:
                    for i in (13, 15, 17, 19, 21):
                        Ln, An = run_with(idc, resid=[(i, list(range(24)), H15[Y][i][0])]); Lp, Ap = run_with(idx, resid=[(i, list(range(24)), H15[Y][i][1])])
                        out["transplant"][f"layers<{i} from {Y}, layers>={i} from {X}"] = summ(Ln, An, Lp, Ap)
        res["sets"][sname] = out; dump("follow" + TAG, res)
    C.attn_from = 15


# ================================================================== stage shift: is the change between two models a fixed vector at the last position?
def stage_shift():
    rng = random.Random(3); rows = []; n = 200 if SMOKE else 1000
    while len(rows) < n:
        a, b = num(rng.randint(1, 5), rng), num(rng.randint(1, 5), rng)
        if a != b: rows.append(row(a, b, tmpl=CANON if rng.random() < 0.6 else rng.choice(VARIANTS)))
    tr, te = rows[:n // 2], rows[n // 2:]; fnw = model.model.norm.weight; WU = model.lm_head.weight; vLD = fnw * (WU[MINUS] - WU[DIG].mean(0))
    def last_acts(rs):
        by = defaultdict(list)
        for i, r in enumerate(rs): by[len(r["ids"])].append(i)
        X = torch.zeros(len(rs), NL + 1, 896, device=dev)
        for _, idx in sorted(by.items()):
            lg, hid = fwd(torch.tensor([rs[i]["ids"] for i in idx], device=dev), hs=True); X[idx] = torch.stack([h[:, -1] for h in hid], 1)
        return X
    keys = ["base", "G3", "G6"] + [f"G{x}" for x in GS if x > 6]; Xtr, Xte, ref = {}, {}, {}
    for key in keys: set_model(key); Xtr[key], Xte[key] = last_acts(tr), last_acts(te); ref[key] = sign_metrics(te)
    ytr = torch.tensor([r["neg"] for r in tr], device=dev).bool(); res = {"ref": ref, "pairs": {}, "layers": list(range(1, NL))}
    def add_last(i, vec=None, per=None):
        def hf(ii):
            def f(h):
                h = h.clone()
                if vec is not None: h[:, -1] += vec
                else: h[:, -1] = per[ii.to(dev)]
                return h
            return [layer_hook(i - 1, f)]
        return hf
    g = torch.Generator(device=dev).manual_seed(0)
    for src, dst in [("G3", "G6"), ("base", "G6"), ("base", "G3")] + ([("G6", "G50"), ("base", "G50")] if "G50" in keys else []):
        Dm = Xtr[dst] - Xtr[src]; delta = Dm.mean(0); r = {}
        r["rel_norm"] = TL(delta.norm(dim=-1) / Xtr[src].norm(dim=-1).mean(0)); r["fixed_share"] = TL(delta.pow(2).sum(-1) / Dm.pow(2).sum(-1).mean(0))     # 1 = the same vector for every prompt
        r["cos_neg_pos"] = TL(F.cosine_similarity(Dm[ytr].mean(0), Dm[~ytr].mean(0), dim=-1)); dm = Xtr[src][ytr].mean(0) - Xtr[src][~ytr].mean(0)
        r["cos_sign_dir"] = TL(F.cosine_similarity(delta, dm, dim=-1)); r["cos_minus_unembed"] = TL(F.cosine_similarity(delta, vLD[None], dim=-1))
        r["cos_next_layer"] = TL(F.cosine_similarity(delta[1:-1], delta[2:], dim=-1)); lens = (delta * fnw) @ WU.T
        r["lens_top"] = [[tok.decode([t]) for t in lens[i].topk(6).indices.tolist()] for i in range(NL + 1)]; r["lens_bottom"] = [[tok.decode([t]) for t in (-lens[i]).topk(6).indices.tolist()] for i in range(NL + 1)]
        r["add_fixed"], r["transplant_last"], r["remove_fixed"], r["add_random"], r["dose"], r["add_sign_dir"] = {}, {}, {}, {}, {}, {}
        for i in (range(1, NL) if not SMOKE else [4, 15]):
            set_model(src); r["add_fixed"][i] = sign_metrics(te, add_last(i, delta[i])); r["transplant_last"][i] = sign_metrics(te, add_last(i, per=Xte[dst][:, i]))
            rv = torch.randn(896, device=dev, generator=g); r["add_random"][i] = sign_metrics(te, add_last(i, rv / rv.norm() * delta[i].norm()))
            if i in (4, 8, 12, 15, 18, 21):
                r["dose"][i] = {s_: sign_metrics(te, add_last(i, s_ * delta[i])) for s_ in (0.5, 1.5, 2.0, 3.0)}
                r["add_sign_dir"][i] = sign_metrics(te, add_last(i, dm[i] / dm[i].norm() * delta[i].norm()))
            set_model(dst); r["remove_fixed"][i] = sign_metrics(te, add_last(i, -delta[i]))
        res["pairs"][f"{src}->{dst}"] = r; log(f"shift {src}->{dst}: add fixed vector at layer 15: {r['add_fixed'][15]} | ref {ref[src]} -> {ref[dst]}"); dump("shift", res)

# ================================================================== stage cmp: how the compare stage (b's digits, layers 8-11) works
def cmp_rows(n_per, n_eq):
    """4-digit minus 4-digit. Stratum k = 1..4: the first k-1 digits are shared, digit k differs, later digits are random. Stratum 5: a == b."""
    rng = random.Random(21); rows = []; dg = lambda i: rng.randint(1 if i == 0 else 0, 9); I = lambda d: int("".join(map(str, d)))
    for k in range(1, 5):
        m = 0
        while m < n_per:
            a = [dg(i) for i in range(4)]; b = a[:k - 1] + [dg(i) for i in range(k - 1, 4)]
            if a[k - 1] == b[k - 1]: continue
            rows.append(row(I(a), I(b), fd=k, da=a, db=b)); m += 1
    for _ in range(n_eq):
        a = [dg(i) for i in range(4)]; rows.append(row(I(a), I(a), fd=5, da=a, db=a))
    assert all(len(r["ids"]) == 24 for r in rows); return rows
def digak_sets(n):
    """Pairs that differ only in digit k of a (prefix shared with b): a_k < b_k (neg) against a_k > b_k (pos)."""
    rng = random.Random(13); S = {}; I = lambda d: int("".join(map(str, d)))
    for k in range(1, 5):
        pairs = []
        while len(pairs) < n:
            b = [rng.randint(1 if i == 0 else 0, 9) for i in range(4)]; lo = 1 if k == 1 else 0
            if not (lo < b[k - 1] < 9): continue
            rest = [rng.randint(0, 9) for _ in range(4 - k)]
            a1 = b[:k - 1] + [rng.randint(lo, b[k - 1] - 1)] + rest; a2 = b[:k - 1] + [rng.randint(b[k - 1] + 1, 9)] + rest
            pairs.append((row(I(a1), I(b)), row(I(a2), I(b))))
        assert all(len(c["ids"]) == 24 and c["neg"] == 1 and x["neg"] == 0 for c, x in pairs); S[k] = pairs
    return S
def cellmeans(X, c, nc):
    S = torch.zeros(nc, X.shape[1], device=dev).index_add_(0, c, X); n = torch.bincount(c, minlength=nc).float()
    return S / n.clamp(min=1)[:, None], n
def anova(Mc):
    """Mc [nx, ny, D] centred cell means -> row effect [nx, D], column effect [ny, D], interaction [nx, ny, D]."""
    r = Mc.mean(1); c = Mc.mean(0); return r, c, Mc - r[:, None] - c[None]
en = lambda t: t.pow(2).sum(-1).mean().item()          # mean over cells of the squared norm
def cmp_collect(rows, bs=400):
    N = len(rows); H = torch.zeros(N, 17, 9, 896, device=dev); HL = torch.zeros(N, 4, 896, device=dev); Z = torch.zeros(N, 12, 4, DM, device=dev); M = torch.zeros(N, 12, 4, 896, device=dev)
    AT = torch.zeros(N, 13, NH, 4, 24, device=dev, dtype=torch.float16); ATa = torch.zeros(13, NH, 9, 24, device=dev); L = torch.zeros(N, device=dev); AM = torch.zeros(N, dtype=torch.long, device=dev)
    for i in range(0, N, bs):
        c = cache_run(torch.tensor([r["ids"] for r in rows[i:i + bs]], device=dev)); s = slice(i, i + bs)
        H[s] = torch.stack([c["hid"][l][:, 6:15] for l in range(17)], 1); HL[s] = torch.stack([c["hid"][l][:, 23] for l in (13, 14, 15, 16)], 1)
        Z[s] = torch.stack([c["z"][l][:, 11:15] for l in range(12)], 1); M[s] = torch.stack([c["mlp"][l][:, 11:15] for l in range(12)], 1)
        at = torch.stack([c["attn"][l] for l in range(13)], 1)                      # [B, 13, heads, dest 6..23, 24]
        AT[s] = at[:, :, :, 5:9].half(); ATa += at[:, :, :, 0:9].sum(0); L[s] = c["ld"]; AM[s] = c["am"]; del c, at
    return dict(H=H, HL=HL, Z=Z, M=M, AT=AT, ATa=ATa / N, L=L, AM=AM)
def cmp_probes(H, tg, tr, te, lam=0.01):
    """Least-squares one-hot classifiers on the residual stream, every layer 0..16 x position 6..14. Test accuracy per target."""
    Y = torch.cat([F.one_hot(l, n).double() for l, n in tg.values()], 1); Y = Y - Y[tr].mean(0); acc = {k: torch.zeros(17, 9) for k in tg}; eye = torch.eye(896, device=dev, dtype=torch.float64)
    for li in range(17):
        for p in range(9):
            X = H[:, li, p]; Xc = (X - X[tr].mean(0)).double(); A = Xc[tr].T @ Xc[tr]; W = torch.linalg.solve(A + (lam * A.diagonal().mean() + 1e-6) * eye, Xc[tr].T @ Y[tr]); P = Xc[te] @ W; o = 0
            for k, (l, n) in tg.items(): acc[k][li, p] = (P[:, o:o + n].argmax(1) == l[te]).float().mean(); o += n
    return acc
def cmp_templates(nl, perm=None):
    """Orthonormal bases (rows, [r, nl*nl]) of scalar tables over (x = a_k, y = b_k) with functions of y alone removed. perm relabels the digits (baseline)."""
    p = torch.arange(nl) if perm is None else perm; X = p[:, None].expand(nl, nl).float(); Y = p[None, :].expand(nl, nl).float(); dl = Y - X
    T = {"eq": [(dl == 0).float()], "step": [torch.sign(dl)], "cmp3": [(dl == 0).float(), torch.sign(dl)], "lin": [dl], "amain": [(X == i).float() for i in range(nl)],
         "toep": [(dl == i).float() for i in range(-(nl - 1), nl)], "circ": [((dl % nl) == i).float() for i in range(nl)]}; out = {}
    for f in range(1, 6): T[f"four{f}"] = [torch.cos(2 * math.pi * f * dl / nl), torch.sin(2 * math.pi * f * dl / nl)]          # Fourier modes of (b_k - a_k) mod 10
    for k, ts in T.items():
        M = torch.stack(ts).double(); M = M - M.mean(1, keepdim=True); U, S, _ = torch.linalg.svd(M.reshape(len(ts), -1).T, full_matrices=False); out[k] = U[:, S > 1e-8 * S.max()].T.float().to(dev)
    return out
_g = torch.Generator().manual_seed(4); TPL = {nl: (cmp_templates(nl), [cmp_templates(nl, torch.randperm(nl, generator=_g)) for _ in range(20)]) for nl in (9, 10)}
def stage_cmp():
    npk, neq, npair, nlen = (300, 150, 30, 40) if SMOKE else (1500, 600, 150, 200)
    rows = cmp_rows(npk, neq); N = len(rows); C.attn_from = 6; LIGHT = bool(os.environ.get("SC_CMP_LIGHT")); Wo = lambda l: model.model.layers[l].self_attn.o_proj.weight
    DA = torch.tensor([r["da"] for r in rows], device=dev); DB = torch.tensor([r["db"] for r in rows], device=dev); FD = torch.tensor([r["fd"] for r in rows], device=dev)
    NEG = torch.tensor([r["neg"] for r in rows], device=dev).bool(); ids_all = torch.tensor([r["ids"] for r in rows], device=dev)
    perm = torch.randperm(N, generator=torch.Generator().manual_seed(0)).to(dev); tr, te = perm[: 3 * N // 4], perm[3 * N // 4:]
    sg = torch.sign(DA - DB); V = torch.zeros_like(sg); v = torch.zeros(N, dtype=torch.long, device=dev)
    for j in range(4): v = torch.where(v == 0, sg[:, j], v); V[:, j] = v
    tg = {}
    for j in range(4): tg[f"a{j + 1}"] = (DA[:, j], 10); tg[f"b{j + 1}"] = (DB[:, j], 10); tg[f"c{j + 1}"] = (sg[:, j] + 1, 3); tg[f"v{j + 1}"] = (V[:, j] + 1, 3)
    tg["sign"] = (NEG.long(), 2); tg["fd"] = (FD - 1, 5)
    res = {"n": N, "pos": POSN[6:15], "a": [r["a"] for r in rows], "b": [r["b"] for r in rows], "fd": FD.tolist(),
           "probe_targets": "a_j, b_j digit; c_j = 0 a_j<b_j, 1 equal, 2 a_j>b_j; v_j = the same for the first j digits read as a number; sign; fd = first differing digit (5: a == b)",
           "probe_majority": {k: R(torch.bincount(l[te], minlength=n).max() / len(te)) for k, (l, n) in tg.items()}, "models": {}}
    WE = model.model.embed_tokens.weight[DIG]; WE = WE - WE.mean(0); res["gram_embed"] = TL(WE @ WE.T, 4)
    for key in ("base", "G6"):
        set_model(key); D = cmp_collect(rows); H = D["H"]; r = {}; dec = FD <= 4
        r["ld_by_fd"] = {k: [R(D["L"][(FD == k) & NEG].mean()) if k < 5 else None, R(D["L"][(FD == k) & ~NEG].mean()), R((D["AM"] == MINUS)[(FD == k) & NEG].float().mean()) if k < 5 else None, R((D["AM"] == MINUS)[(FD == k) & ~NEG].float().mean())] for k in range(1, 6)}
        log(f"cmp {key}: LD neg, LD pos, '-' on neg, '-' on pos by first differing digit {r['ld_by_fd']}")
        # 1. per-prompt numbers for the regressions done afterwards: projections on class-mean-difference directions, attention of head 12.8 from b's last digit
        def proj(X, sel):
            m1, m0 = X[sel & NEG].mean(0), X[sel & ~NEG].mean(0); dm = m1 - m0; return ((X - (m1 + m0) / 2) @ dm) / dm.pow(2).sum()
        pr = {f"b{j}_h{li}": proj(H[:, li, 4 + j], FD == j) for j in range(1, 5) for li in (8, 10, 12)}
        pr.update({f"b4_h{li}": proj(H[:, li, 8], dec) for li in (13, 14, 16)}); pr.update({f"last_h{li}": proj(D["HL"][:, i], dec) for i, li in enumerate((13, 14, 15, 16))})
        r["rows"] = {"ld": TL(D["L"], 2), "minus": (D["AM"] == MINUS).int().tolist(), "proj": {k: TL(v_, 3) for k, v_ in pr.items()}, "attn_12_8_from_b4": TL(D["AT"][:, 12, 8, 3, 6:15].float(), 3)}
        ATm = D["AT"].float().mean(0); r["attn_from_b"] = TL(ATm, 3); r["attn_from_a_op"] = TL(D["ATa"][:, :, 0:5], 3)
        r["attn_from_b4_by_fd"] = {l: TL(torch.stack([D["AT"][FD == k, l, :, 3, 6:15].float().mean(0) for k in range(1, 6)]), 3) for l in (11, 12)}        # [stratum, head, source 6..14]
        # 2. probes
        r["probe"] = {k: TL(v_, 3) for k, v_ in cmp_probes(H, tg, tr, te).items()}; log("cmp probes done")
        # 3. digit geometry (Gram matrices of the centred digit means; Fourier spectra are computed from them afterwards)
        def gram_by(X, lab, first):
            off = 1 if first else 0; nl = 10 - off; Mc, cnt = cellmeans(X, lab - off, nl); Mc = Mc - Mc.mean(0); return TL(Mc @ Mc.T, 3)
        r["gram_own"] = {p: [gram_by(H[:, li, p], (DA[:, p] if p < 4 else DB[:, p - 5]), p in (0, 5)) for li in range(17)] for p in (0, 1, 2, 3, 5, 6, 7, 8)}
        r["gram_prev"] = {p: [gram_by(H[:, li, p], DA[:, p - 1], p == 1) for li in range(17)] for p in (1, 2, 3, 4)}            # a's previous digit, read at a2, a3, a4, op
        r["gram_prev2"] = {p: [gram_by(H[:, li, p], DA[:, p - 2], p == 2) for li in range(17)] for p in (2, 3, 4)}
        # 4. the (a_k, b_k) table at b_k while the prefix is still undecided. Cell means of the residual stream; the b_k effect (b's own digit) is removed and
        #    the rest R = a_k effect + interaction is tested against templates: "eq" a_k == b_k, "step" sign(b_k - a_k), "lin" a ramp in a_k, "amain" any function
        #    of a_k, "toep" any function of b_k - a_k, "circ" any function of (b_k - a_k) mod 10. Energies are given on all rows and cross-validated (two halves).
        r["cell"] = {}; vecs = {}; gcpu = torch.Generator().manual_seed(1); unit = lambda v: v / v.norm()
        for k in range(1, 5):
            off = 1 if k == 1 else 0; nl = 10 - off; idx = (FD >= k).nonzero()[:, 0]; x = DA[idx, k - 1] - off; y = DB[idx, k - 1] - off; cell = x * nl + y; o = {"levels": list(range(off, 10)), "layers": {}}
            half = (torch.rand(len(idx), generator=gcpu) < 0.5).to(dev); TP, TPP = TPL[nl]; ten = lambda B, R1, R2: (((B @ R1) * (B @ R2)).sum() / nl ** 2).item()
            def cm(X, cell=cell, nc=nl * nl):
                Mc, cnt = cellmeans(X, cell, nc); miss = cnt == 0
                if miss.any(): Mc[miss] = Mc[~miss].mean(0)
                return Mc - Mc.mean(0), int(miss.sum())
            def rem_b(Mc, nx=nl): M3 = Mc.view(nx, -1, Mc.shape[-1]); return (M3 - M3.mean(0, keepdim=True)).reshape(Mc.shape)
            for li in range(17):
                X = H[idx, li, 4 + k]; Mc, nm = cm(X); rr, cc_, II = anova(Mc.view(nl, nl, -1)); Rt = rem_b(Mc); R1 = rem_b(cm(X[half], cell[half])[0]); R2 = rem_b(cm(X[~half], cell[~half])[0])
                U, S, Vh = torch.linalg.svd(Rt, full_matrices=False); tp = {nm_: [R(ten(B, Rt, Rt), 4), R(ten(B, R1, R2), 4)] for nm_, B in TP.items()}; tp["tot"] = [R((Rt * Rt).sum() / nl ** 2, 4), R((R1 * R2).sum() / nl ** 2, 4)]
                o["layers"][li] = {"E": [R(en(rr), 4), R(en(cc_), 4), R(en(II), 4), R(en(X - X.mean(0)), 4)], "tpl": tp, "tpl_perm": {nm_: R(np.mean([ten(P_[nm_], R1, R2) for P_ in TPP]), 4) for nm_ in ("step", "cmp3", "lin", "toep", "circ")},
                                   "S": TL(S[:20], 3), "S2": R(S.pow(2).sum(), 3), "sc": TL(U[:, :10] * S[:10], 3), "gram_a": TL(rr @ rr.T, 3), "gram_b": TL(cc_ @ cc_.T, 3), "missing": nm}
                if li == 12:
                    g = cellmeans(X, cell, nl * nl)[0].mean(0); vs, ve = (TP["step"] @ Rt)[0], (TP["eq"] @ Rt)[0]; st_ = H[:, 12, 4 + k]; dm = st_[(FD == k) & NEG].mean(0) - st_[(FD == k) & ~NEG].mean(0)
                    vecs[k] = dict(step=vs, eq=ve, dm=dm, g=g, clock=torch.cat([TP["four1"] @ Rt, TP["four5"] @ Rt])); ps, pe = (st_ - g) @ unit(vs), (st_ - g) @ unit(ve); o["proj_cell"] = {"step": TL(Mc @ unit(vs), 3), "eq": TL(Mc @ unit(ve), 3)}
                    r["rows"]["proj"][f"step{k}"] = TL(ps, 3); r["rows"]["proj"][f"eq{k}"] = TL(pe, 3)
                    if k > 1:      # the same two read-outs when the prefix has already decided the sign: is the local comparison still made?
                        o["decided"] = {}
                        for nm_, pv in (("neg", True), ("pos", False)):
                            i2 = ((FD < k) & (NEG == pv)).nonzero()[:, 0]; c2 = DA[i2, k - 1] * 10 + DB[i2, k - 1]
                            o["decided"][nm_] = {"step": TL(cellmeans(ps[i2, None], c2, 100)[0][:, 0], 3), "eq": TL(cellmeans(pe[i2, None], c2, 100)[0][:, 0], 3)}
                    R12 = Rt
            # which components write the table at layer 12: embedding + heads + MLPs of layers 0..11 (exact sum)
            Bs, Be, Ba = TP["step"], TP["eq"], TP["amain"]; As = Ba @ R12; e_a = (As * As).sum(); e_i = (R12 * R12).sum() - e_a; vs, ve = (Bs @ R12)[0], (Be @ R12)[0]
            def cstat(Xc):
                Rc = rem_b(cm(Xc)[0]); Ac = Ba @ Rc; ea = (Ac * Ac).sum(); ei = (Rc * Rc).sum() - ea
                return [R(ea / nl ** 2, 4), R(ei / nl ** 2, 4), R((Ac * As).sum() / e_a, 4), R(((Rc * R12).sum() - (Ac * As).sum()) / e_i, 4), R(((Bs @ Rc)[0] @ vs) / (vs @ vs), 4), R(((Be @ Rc)[0] @ ve) / (ve @ ve), 4)]
            tot = H[idx, 0, 4 + k].clone(); comp = {"emb": cstat(H[idx, 0, 4 + k])}; heads = torch.zeros(12, NH, 6)
            for l in range(12):
                comp[f"mlp{l}"] = cstat(D["M"][idx, l, k - 1]); tot += D["M"][idx, l, k - 1]; ao = D["Z"][idx, l, k - 1] @ Wo(l).T; comp[f"attn{l}"] = cstat(ao); tot += ao
                for h in range(NH): heads[l, h] = torch.tensor(cstat(D["Z"][idx, l, k - 1, HS(h)] @ Wo(l)[:, HS(h)].T))
            o["comp"] = comp; o["heads"] = TL(heads, 4); o["sum_check"] = R((tot - H[idx, 12, 4 + k]).abs().max(), 5)
            o["comp_cols"] = "energy of the a_k effect and of the interaction in the component's own output; share it writes of the residual's a_k effect, interaction, step pattern, equality pattern (layer 12)"
            # the digit after a_k: is a_{k+1} also present at b_k?
            if k < 4:
                c3 = DA[idx, k] * nl + y; cm3 = lambda X: cm(X, c3, 10 * nl)[0].view(10, nl, -1); o["next"] = {"resid": {}, "heads": None}; hn = torch.zeros(12, NH)
                for li in range(17): a3 = anova(cm3(H[idx, li, 4 + k])); o["next"]["resid"][li] = {"E": [R(en(t), 4) for t in a3], "gram": TL(a3[0] @ a3[0].T, 3)}
                for l in range(12):
                    for h in range(NH): hn[l, h] = en(anova(cm3(D["Z"][idx, l, k - 1, HS(h)] @ Wo(l)[:, HS(h)].T))[0])
                o["next"]["heads"] = TL(hn, 4)
            r["cell"][k] = o; L12 = o["layers"][12]; log(f"cmp {key} digit {k}: layer 12: a_k effect, b_k effect, interaction, total variance {L12['E']}; templates [all rows, cross-validated] {L12['tpl']}; shuffled digits {L12['tpl_perm']}; sum check {o['sum_check']}")
        vn = [f"{t}{k}" for t in ("step", "eq", "dm") for k in range(1, 5)]; VV = torch.stack([unit(vecs[k][t]) for t in ("step", "eq", "dm") for k in range(1, 5)]); r["dir_names"] = vn; r["dir_cos"] = TL(VV @ VV.T, 3)
        # 5. probes fitted and tested inside stratum 1 only, where all eight digits are independent of each other
        i1 = (FD == 1).nonzero()[:, 0]; n1 = len(i1); p1 = torch.randperm(n1, generator=torch.Generator().manual_seed(2)).to(dev)
        tg1 = {k_: (l[i1], n) for k_, (l, n) in tg.items() if k_[0] in "abc"}; r["probe_indep"] = {k_: TL(v_, 3) for k_, v_ in cmp_probes(H[i1], tg1, p1[: 3 * n1 // 4], p1[3 * n1 // 4:], lam=0.1).items()}
        if key == "G6":      # 6. causal checks at the deciding digit: remove or add directions in the residual stream of b_k after layer 11 (h12), prompts of stratum k
            r["steer"] = {}; gg = torch.Generator(device=dev).manual_seed(3)
            for k in range(1, 5):
                rk = (FD == k).nonzero()[:, 0]; ng = NEG[rk]; pk = 10 + k; vs, ve, ck = unit(vecs[k]["step"]), unit(vecs[k]["eq"]), vecs[k]["clock"]; Xk = H[rk, 12, 4 + k]; mu = Xk.mean(0); gapv = Xk[ng].mean(0) - Xk[~ng].mean(0)
                ck = ck - (ck @ vs)[:, None] * vs; Qc = torch.linalg.qr(ck.T)[0].T; Qsc = torch.linalg.qr(torch.cat([vs[None], ck]).T)[0].T           # clock directions (modes 1 and 5) with the step direction taken out
                rnd = torch.randn(4, 896, device=dev, generator=gg); Qr3 = torch.linalg.qr(rnd[1:].T)[0].T; amt = (gapv @ vs).item()
                def run(f, sel=None):
                    ii = ids_all[rk if sel is None else rk[sel]]; hk = layer_hook(11, f) if f else None
                    try: L = torch.cat([ld(fwd(ii[i:i + 1000])[0]) for i in range(0, len(ii), 1000)])
                    finally:
                        if hk: hk.remove()
                    return [R(L[ng].mean()), R(L[~ng].mean()), R((L[ng] > 0).float().mean()), R((L[~ng] > 0).float().mean())] if sel is None else [R(L.mean()), R((L > 0).float().mean())]
                def abl(Q):
                    def f(h): h = h.clone(); x = h[:, pk]; h[:, pk] = x - ((x - mu) @ Q.T) @ Q; return h
                    return f
                def add(v):
                    def f(h): h = h.clone(); h[:, pk] += v; return h
                    return f
                o = {"cols": "ablations: LD neg, LD pos, '-' rate on neg, on pos; additions: LD and '-' rate of the prompts changed", "gap along step": R(amt), "norm of the class-mean difference": R(gapv.norm()),
                     "cos(step, class-mean difference)": R(vs @ unit(gapv)), "none": run(None), "ablate step": run(abl(vs[None])), "ablate equal": run(abl(ve[None])), "ablate clock (modes 1, 5; 3 directions)": run(abl(Qc)),
                     "ablate step and clock": run(abl(Qsc)), "ablate the class-mean difference direction": run(abl(unit(gapv)[None])), "ablate 1 random direction": run(abl(unit(rnd[0])[None])), "ablate 3 random directions": run(abl(Qr3)),
                     "pos prompts + step": run(add(amt * vs), ~ng), "neg prompts - step": run(add(-amt * vs), ng), "pos prompts + 2 x step": run(add(2 * amt * vs), ~ng), "pos prompts + equal (same size)": run(add(amt * ve), ~ng),
                     "pos prompts + random (same size)": run(add(amt * unit(rnd[0])), ~ng), "pos prompts + class-mean difference": run(add(gapv), ~ng), "neg prompts - class-mean difference": run(add(-gapv), ng)}
                r["steer"][k] = o; log(f"cmp steer digit {k}: {o}")
        res["models"][key] = r
        if key == "G6":
            mass = ATm[:, :, :, 6:11].sum(-1).mean(-1); top = mass.flatten().argsort(descending=True)[:12].tolist()
            short = sorted(set([(i // NH, i % NH) for i in top] + [(9, 11), (8, 7), (10, 2), (0, 11), (1, 9), (4, 12), (12, 8)]))
        del D, H; torch.cuda.empty_cache()
        if not LIGHT: dump("cmp", res)
    if LIGHT: dump("cmp_steer", {"steer": res["models"]["G6"]["steer"]}); C.attn_from = 15; return        # SC_CMP_LIGHT=1: only the per-model analyses, and only the causal checks are written
    # ---- G6 only from here: attention knock-outs on the stratified prompts (per-prompt LD is saved, so any split can be made afterwards)
    set_model("G6"); A_, OP_, B_ = [6, 7, 8, 9], [10], [11, 12, 13, 14]; AO = A_ + OP_; eb = [([11 + i for i in range(j)], [11 + j]) for j in range(1, 4)]
    KN = {"none": ([], None), "b_j<-earlier b": (eb, None), "b_j<-earlier b, layers 0-7": (eb, range(0, 8)), "b_j<-earlier b, layers 8-11": (eb, range(8, 12)), "b_j<-earlier b, layers 12-23": (eb, range(12, NL)),
          "b_j<-b_(j-1) only": ([([10 + j], [11 + j]) for j in range(1, 4)], None), "b_j<-b_i, i<j-1": ([([11 + i for i in range(j - 1)], [11 + j]) for j in range(2, 4)], None),
          "b_j<-a_j": ([([6 + j], [11 + j]) for j in range(4)], None), "b_j<-token after a_j": ([([7 + j], [11 + j]) for j in range(4)], None),
          "b_j<-a_j and the token after": ([([6 + j, 7 + j], [11 + j]) for j in range(4)], None), "b_j<-a_i, i<j": ([([6 + i for i in range(j)], [11 + j]) for j in range(1, 4)], None),
          "b_j<-a/op later than the token after a_j": ([([p for p in AO if p > 7 + j], [11 + j]) for j in range(3)], None),
          "token after a_j<-a_j": ([([6 + j], [7 + j]) for j in range(4)], None), "a,op<-earlier a": ([([6 + i for i in range(j)], [6 + j]) for j in range(1, 5)], None),
          "b4<-b1..b3, layer 12": ([([11, 12, 13], [14])], [12]), "b4<-b1..b3, layers 12-13": ([([11, 12, 13], [14])], [12, 13]), "b4<-b1..b3, all layers but 12": ([([11, 12, 13], [14])], [l for l in range(NL) if l != 12]),
          "b4<-b1..b3": ([([11, 12, 13], [14])], None), "B<-OP": ([(OP_, B_)], None), "B<-A": ([(A_, B_)], None), "B<-A, layers 8-11": ([(A_, B_)], range(8, 12)), "B<-A, layers 0-7": ([(A_, B_)], range(0, 8))}
    res["knock"] = {}
    for name, (edges, layers) in KN.items():
        bm = block_mask(edges); blk = {l: bm for l in (layers if layers is not None else range(NL))}
        L = torch.cat([run_with(ids_all[i:i + 1000], block=blk)[0] for i in range(0, N, 1000)]); res["knock"][name] = TL(L, 2)
        log(f"cmp knock {name}: '-' on neg {R((L[NEG] > 0).float().mean())}, on pos {R((L[~NEG] > 0).float().mean())}")
    dump("cmp", res)
    # ---- the route of a's digit k to b: pairs that differ only in a_k
    S = digak_sets(npair); res["route"] = {}; LH = range(13) if not SMOKE else [0, 9]; LR = range(16) if not SMOKE else [0, 9]
    def summ(Ln, An, Lp, Ap): return [R(Ln.mean()), R(Lp.mean()), R((An == MINUS).float().mean()), R((Ap == MINUS).float().mean())]
    for k in range(1, 5):
        pairs = S[k]; idc, idx_ = ids_of(pairs, 0), ids_of(pairs, 1); cc, cx = cache_run(idc), cache_run(idx_); gap = (cc["ld"] - cx["ld"]).mean().item(); pa, pn, pk = 5 + k, 6 + k, 10 + k
        o = {"example": [pairs[0][0]["q"], pairs[0][1]["q"]], "ld_neg": R(cc["ld"].mean()), "ld_pos": R(cx["ld"].mean()), "gap": R(gap), "positions a_k, token after, b_k": [pa, pn, pk]}
        to_neg = lambda L: R(((L - cx["ld"]).mean() / gap), 4); to_pos = lambda L: R(((cc["ld"] - L).mean() / gap), 4)
        both = lambda zc, zx: [to_neg(run_with(idx_, zp=zc)[0]), to_pos(run_with(idc, zp=zx)[0])]
        o["resid_cols"] = list(range(6, 15)) + [23]; o["resid"] = {l + 1: [to_neg(run_with(idx_, resid=[(l + 1, [p], cc["hid"][l + 1])])[0]) for p in o["resid_cols"]] for l in LR}
        Hd = torch.zeros(13, NH, 4)
        for l in LH:
            for h in range(NH):
                Hd[l, h, 0], Hd[l, h, 1] = both({l: [(HS(h), pk, cc["z"][l])]}, {l: [(HS(h), pk, cx["z"][l])]})
                if l < 12: Hd[l, h, 2], Hd[l, h, 3] = both({l: [(HS(h), pn, cc["z"][l])]}, {l: [(HS(h), pn, cx["z"][l])]})
        o["head_cols"] = ["to_neg at b_k", "to_pos at b_k", "to_neg at the token after a_k", "to_pos at the token after a_k"]; o["head"] = TL(Hd, 4)
        o["mlp"] = {l: [to_neg(run_with(idx_, mlp=[(l, [p], cc["mlp"][l])])[0]) for p in (pk, pn)] + [to_pos(run_with(idc, mlp=[(l, [p], cx["mlp"][l])])[0]) for p in (pk, pn)] for l in (range(14) if not SMOKE else [9])}
        kn = {}; later = list(range(pa + 1, 24))
        def kn_run(name, edges, layers=range(NL)):
            bm = block_mask(edges); blk = {l: bm for l in layers}; kn[name] = summ(*run_with(idc, block=blk), *run_with(idx_, block=blk))
        kn_run("none", []); kn_run("b_k<-a_k", [([pa], [pk])]); kn_run("b_k<-token after a_k", [([pn], [pk])]); kn_run("b_k<-a_k and the token after", [([pa, pn], [pk])])
        kn_run("b_k<-A,OP", [(AO, [pk])]); kn_run("b_k<-A,OP except a_k", [([p for p in AO if p != pa], [pk])]); kn_run("b_k<-A,OP except the token after", [([p for p in AO if p != pn], [pk])])
        kn_run("b_k<-A,OP except a_k and the token after", [([p for p in AO if p not in (pa, pn)], [pk])]); kn_run("token after a_k<-a_k", [([pa], [pn])])
        kn_run("nothing may read a_k", [([pa], later)]); kn_run("only the token after may read a_k", [([pa], [p for p in later if p != pn])]); kn_run("only b_k may read a_k", [([pa], [p for p in later if p != pk])])
        kn_run("only b_k and the token after may read a_k", [([pa], [p for p in later if p not in (pk, pn)])]); kn_run("only b digits may read a_k", [([pa], [p for p in later if p not in B_])])
        kn_run("B<-a_k", [([pa], B_)]); kn_run("B<-token after a_k", [([pn], B_)]); kn_run("later b digits<-A,OP", [(AO, [p for p in B_ if p > pk])] if k < 4 else [])
        for nm_, ls in (("layers 0-7", range(0, 8)), ("layers 8-11", range(8, 12)), ("layers 12-23", range(12, NL))): kn_run(f"b_k<-A,OP, {nm_}", [(AO, [pk])], ls)
        o["knock"] = kn
        # value patching on edges: the reader keeps its own attention pattern but receives the other prompt's values from the named sources
        VP = lambda dests, srcs, c, layers=range(NL), hs=slice(0, NH): {l: [(hs, dests, srcs, c["v"][l])] for l in layers}
        vboth = lambda dests, srcs, **kw: [to_neg(run_with(idx_, vp=VP(dests, srcs, cc, **kw))[0]), to_pos(run_with(idc, vp=VP(dests, srcs, cx, **kw))[0])]
        ve = {"b_k reads a_k": vboth([pk], [pa]), "b_k reads the token after a_k": vboth([pk], [pn]), "b_k reads a_k and the token after": vboth([pk], [pa, pn]), "b_k reads any a digit or the operator": vboth([pk], AO),
              "any b digit reads any a digit or the operator": vboth(B_, AO), "b digits other than b_k read a/op": vboth([p for p in B_ if p != pk], AO), "positions after b read a/op": vboth(list(range(15, 24)), AO),
              "the token after reads a_k": vboth([pn], [pa]), "a/op positions after a_k read a_k": vboth([p for p in AO if p > pa], [pa]), "every later position reads a_k": vboth(later, [pa]),
              "any b digit reads a_k": vboth(B_, [pa]), "any b digit reads the token after a_k": vboth(B_, [pn])}
        for nm_, ls in (("layers 0-3", range(0, 4)), ("layers 4-7", range(4, 8)), ("layers 8-11", range(8, 12)), ("layers 12-23", range(12, NL))): ve[f"b_k reads any a digit or the operator, {nm_}"] = vboth([pk], AO, layers=ls)
        o["value"] = ve; o["value_layer_cols"] = ["b_k reads a_k: to_neg, to_pos", "b_k reads the token after: to_neg, to_pos", "b_k reads any a/op: to_neg, to_pos"]
        o["value_layer"] = {l: vboth([pk], [pa], layers=[l]) + vboth([pk], [pn], layers=[l]) + vboth([pk], AO, layers=[l]) for l in LH}; Hv = torch.zeros(13, NH, 2)
        for l in LH:
            for h in range(NH): Hv[l, h, 0], Hv[l, h, 1] = vboth([pk], AO, layers=[l], hs=slice(h, h + 1))
        o["value_head"] = TL(Hv, 4); res["route"][k] = o; log(f"cmp route digit {k}: gap {o['gap']}, b_k<-a_k {kn['b_k<-a_k']}, b_k<-token after {kn['b_k<-token after a_k']}"); dump("cmp", res)
    # ---- other operand lengths: is the reading head aligned by a fixed offset or by digit place?
    rng = random.Random(5); res["lengths"] = {"heads": [f"{l}.{h}" for l, h in short], "sets": {}}
    for da, db in [(3, 3), (5, 5), (4, 3), (3, 4), (5, 4), (4, 5), (2, 4), (4, 2), (4, 4)]:
        rs = [row(*pair_len(da, db, rng)) for _ in range(nlen)]; c = cache_run(torch.tensor([r_["ids"] for r_ in rs], device=dev)); ng = torch.tensor([r_["neg"] for r_ in rs], device=dev).bool()
        res["lengths"]["sets"][f"{da}|{db}"] = {"sign_acc": R(((c["am"] == MINUS) == ng).float().mean()), "src": ["a%d" % (i + 1) for i in range(da)] + ["op"] + ["b%d" % (i + 1) for i in range(db)],
                                               "attn": {f"{l}.{h}": TL(c["attn"][l][:, h, 1 + da: 1 + da + db, 6: 7 + da + db].mean(0), 3) for l, h in short}}
    dump("cmp", res); C.attn_from = 15

# ================================================================== stage ptr (probe transfer between subtraction and addition, re-scored)
def auc(s, y):
    """s [N, P] scores, y [N] bool -> AUC per column (P(score of a y=1 row > score of a y=0 row), ties count half)."""
    a, b = s[y], s[~y]; out = []
    for p in range(s.shape[1]):
        c = (a[:, p, None] > b[None, :, p]).float().mean() + 0.5 * (a[:, p, None] == b[None, :, p]).float().mean(); out.append(c)
    return torch.stack(out)
def best_thr(s, y):
    """Threshold per column that maximises training accuracy of (s > t) == y."""
    o = s.argsort(0); ys = y[o].float(); n = s.shape[0]
    # predicting 1 for rows ranked above i: correct = (#y0 at or below i) + (#y1 above i)
    c0 = (1 - ys).cumsum(0); c1 = ys.cumsum(0); acc = (c0 + (c1[-1] - c1)) / n; i = acc.argmax(0)
    ss = s.gather(0, o); nx = torch.minimum(i + 1, torch.tensor(n - 1, device=s.device))
    return (ss.gather(0, i[None])[0] + ss.gather(0, nx[None])[0]) / 2
def stage_ptr():
    """The probe for a < b fitted on subtraction prompts, scored on addition prompts (and back): accuracy with its own threshold,
    AUC (no threshold), accuracy with the threshold refitted on addition training prompts (direction kept), where the addition
    classes sit along the subtraction direction, and the cosine between the two directions. Layers 0-23 (24 is after the final norm)."""
    N = 600 if SMOKE else 4000; ntr = N * 3 // 4
    sub, add = probe_sets(N); y = torch.tensor([r["neg"] for r in sub], device=dev).bool()
    tr = torch.arange(N, device=dev) < ntr; te = ~tr; ytr, yte = y[tr], y[te]
    res = {"pnames": PNAMES, "N": N, "ntr": ntr, "layers": list(range(NL)), "models": {}}
    KEYS = ["acc_mid", "acc_refit_mid", "acc_refit_best", "auc", "auc_own", "acc_own", "shift", "own_gap", "neg_mean", "pos_mean", "own_neg_mean", "own_pos_mean"]
    for key in ["base", "G3", "G6"] + ([] if SMOKE else ["G50"]):
        set_model(key); Xs, _, _ = get_acts(sub); Xa, _, _ = get_acts(add); log(f"ptr {key}: activations cached")
        r = {"cos_dm": [], "cos_w": [], "cos_dm_add_vs_mean_shift": []}
        for d in ("sub2add", "add2sub"): r[d] = {k_: [] for k_ in KEYS}
        for l in range(NL):
            XS, XA = Xs[:, l].to(dev), Xa[:, l].to(dev)
            pS, pA = fit_probes(XS[tr], ytr), fit_probes(XA[tr], ytr)
            r["cos_dm"].append(TL(F.cosine_similarity(pS[0], pA[0], dim=-1))); r["cos_w"].append(TL(F.cosine_similarity(pS[1], pA[1], dim=-1)))
            r["cos_dm_add_vs_mean_shift"].append(TL(F.cosine_similarity(XA.mean(0) - XS.mean(0), pS[1], dim=-1)))   # does the operator move activations along the sub probe?
            for d, (Xf, pf, Xt) in {"sub2add": (XS, pS, XA), "add2sub": (XA, pA, XS)}.items():
                dm, w, mid = pf; o = r[d]
                sf = ((Xf - mid) * w).sum(-1); st = ((Xt - mid) * w).sum(-1)            # projections, own set and other set [N, P]
                sd = sf[te].std(0)                                                        # unit: spread of the own test projections
                o["acc_own"].append(TL(((sf[te] > 0) == yte[:, None]).float().mean(0))); o["auc_own"].append(TL(auc(sf[te], yte)))
                o["acc_mid"].append(TL(((st[te] > 0) == yte[:, None]).float().mean(0))); o["auc"].append(TL(auc(st[te], yte)))
                tm = (st[tr][ytr].mean(0) + st[tr][~ytr].mean(0)) / 2
                o["acc_refit_mid"].append(TL(((st[te] > tm) == yte[:, None]).float().mean(0)))
                o["acc_refit_best"].append(TL(((st[te] > best_thr(st[tr], ytr)) == yte[:, None]).float().mean(0)))
                o["shift"].append(TL((st[te].mean(0) - sf[te].mean(0)) / sd))
                o["own_gap"].append(TL((sf[te][yte].mean(0) - sf[te][~yte].mean(0)) / sd))
                o["neg_mean"].append(TL(st[te][yte].mean(0) / sd)); o["pos_mean"].append(TL(st[te][~yte].mean(0) / sd))
                o["own_neg_mean"].append(TL(sf[te][yte].mean(0) / sd)); o["own_pos_mean"].append(TL(sf[te][~yte].mean(0) / sd))
        res["models"][key] = r; Pl = len(PNAMES) - 1
        log(f"ptr {key} LAST by layer: acc_mid", [x[Pl] for x in r["sub2add"]["acc_mid"]], "auc", [x[Pl] for x in r["sub2add"]["auc"]],
            "refit", [x[Pl] for x in r["sub2add"]["acc_refit_mid"]], "cos_w", [x[Pl] for x in r["cos_w"]])
        del Xs, Xa; dump("ptr", res)

# ================================================================== stage fill (the copy-step and b <- a tests on all three sets)
def stage_fill():
    """The follow-up knock-outs of stage follow for DIGb (repeat, as a check), DIGa and LEN: 200 pairs, '-' rates and LDs of the neg and pos prompts.
    In LEN a, the operator and b sit at different tokens in the two prompts, so the b <- a blocks use each prompt's own positions."""
    n = 40 if SMOKE else 200; S = aligned_sets(n); res = {"n": n, "cols": ["LD neg", "LD pos", "'-' rate neg", "'-' rate pos"], "sets": {}}
    parts = lambda la: (list(range(6, 6 + la)), [6 + la], list(range(7 + la, 15)))          # token positions of a, the operator, b
    for sname, pairs in S.items():
        idc, idx = ids_of(pairs, 0), ids_of(pairs, 1); P = [parts(len(str(pairs[0][j]["a"]))) for j in (0, 1)]; res["sets"][sname] = {}
        for key in ("G3", "G6"):
            set_model(key); cx = cache_run(idx); kn = {}
            def rec(name, on, op): kn[name] = [R(on[0].mean()), R(op[0].mean()), R((on[1] == MINUS).float().mean()), R((op[1] == MINUS).float().mean())]
            def block(name, en, ep, layers=range(NL)):
                bn, bp = block_mask(en), block_mask(ep); rec(name, run_with(idc, block={l: bn for l in layers}), run_with(idx, block={l: bp for l in layers}))
            block("none", [], [])
            for l in range(8, 22): e = [(GROUPS["OPER"], [23])]; block(f"LAST<-OPER layer {l}", e, e, [l])
            block("LAST<-OPER all layers", e, e); e = [([14], [23])]; block("LAST<-last operand token, all layers", e, e)
            for l in range(8, 22): block(f"LAST<-last operand token, layer {l}", e, e, [l]); e2 = [(list(range(6, 14)), [23])]; block(f"LAST<-operand tokens but the last, layer {l}", e2, e2, [l])
            for k in (2, 3):
                ek = [(list(range(15 - k, 15)), [23])]; block(f"LAST<-last {k} operand tokens, all layers", ek, ek)
                for l in range(8, 22): block(f"LAST<-last {k} operand tokens, layer {l}", ek, ek, [l])
            # knock-out at the answer position: the head gets the output it has on the paired positive prompt
            for nm, cols in (("14.13", [13]), ("14.5", [5]), ("14.13+14.5", [13, 5]), ("all of layer 14", None)):
                zp = {14: [(slice(0, DM) if cols is None else HS(h), 23, cx["z"][14]) for h in (cols or [0])]}; L, A = run_with(idc, zp=zp)
                kn["knock-out " + nm] = [R(L.mean()), None, R((A == MINUS).float().mean()), None]
            for a, b in ((0, 4), (4, 8), (8, 12), (12, 16), (0, 8), (8, 16), (0, 24)): block(f"B<-A layers {a}-{b - 1}", *[[(p[0], p[2])] for p in P], range(a, b))
            block("B<-OP all layers", *[[(p[1], p[2])] for p in P]); block("B<-A,OP all layers", *[[(p[0] + p[1], p[2])] for p in P])
            block("B<-A,OP layers 8-11", *[[(p[0] + p[1], p[2])] for p in P], range(8, 12)); block("b_last<-earlier b", *[[(p[2][:-1], p[2][-1:])] for p in P])
            res["sets"][sname][key] = kn; log(f"fill {sname} {key}:", json.dumps(kn))
    dump("fill", res)

def stage_wprobe():
    """Who writes the direction of a linear probe for a_k < b_k at b_k after layer 11 (h12)? Prompts whose first k-1 digits are tied. Two probes per digit: logistic regression and shrinkage LDA.
    Shares per component (embedding, attention and MLP of layers 0..11, exact sum): "class" = of the probe's neg - pos gap on held-out prompts; "table" = of the step pattern along the probe with b_k's own
    effect removed, i.e. the measure of stage cmp with the probe's direction in place of the averaged one."""
    rows = cmp_rows(300 if SMOKE else 4000, 100 if SMOKE else 1000); N = len(rows); C.attn_from = 15; Wo = lambda l: model.model.layers[l].self_attn.o_proj.weight; T = lambda f: torch.tensor([f(r) for r in rows], device=dev)
    DA, DB, FD, NEG, ids = T(lambda r: r["da"]), T(lambda r: r["db"]), T(lambda r: r["fd"]), T(lambda r: r["neg"]).bool(), T(lambda r: r["ids"]); unit = lambda v: v / v.norm(); res = {"n": N, "models": {}}
    names = ["emb"] + [f"{t}{l}" for l in range(12) for t in ("attn", "mlp")]
    for key in ("base", "G6"):
        set_model(key); X12 = torch.zeros(N, 4, 896, device=dev); CP = torch.zeros(N, 4, 25, 896, device=dev, dtype=torch.float32); L0 = torch.zeros(N, device=dev); res["models"][key] = {}
        for i in range(0, N, 500):
            c = cache_run(ids[i:i + 500]); s = slice(i, i + 500); X12[s] = c["hid"][12][:, 11:15]; L0[s] = c["ld"]; CP[s, :, 0] = c["hid"][0][:, 11:15]
            for l in range(12): CP[s, :, 1 + 2 * l] = c["z"][l][:, 11:15] @ Wo(l).T; CP[s, :, 2 + 2 * l] = c["mlp"][l][:, 11:15]
            del c
        for k in range(1, 5):
            i1 = (FD == k).nonzero()[:, 0]; p = torch.randperm(len(i1), generator=torch.Generator().manual_seed(k)).to(dev); tr, te = i1[p[: 3 * len(p) // 4]], i1[p[3 * len(p) // 4:]]; H = X12[:, k - 1]; y = NEG.double()
            mu = H[tr].mean(0); m1, m0 = H[tr][NEG[tr]].mean(0), H[tr][~NEG[tr]].mean(0); Xw = (H[tr] - torch.where(NEG[tr][:, None], m1, m0)).double(); S = Xw.T @ Xw / len(tr); I_ = torch.eye(896, device=dev, dtype=torch.float64)
            W = {"LDA": torch.linalg.solve(S + 0.01 * S.diagonal().mean() * I_, (m1 - m0).double()).float()}
            sd = H[tr].std(0).mean(); A = ((H[tr] - mu) / sd).double(); w = torch.zeros(897, device=dev, dtype=torch.float64, requires_grad=True); opt = torch.optim.LBFGS([w], max_iter=300, line_search_fn="strong_wolfe")
            @torch.enable_grad()
            def clo(): opt.zero_grad(); q = F.binary_cross_entropy_with_logits(A @ w[:896] + w[896], y[tr]) + 1e-3 * w[:896].pow(2).sum(); q.backward(); return q
            opt.step(clo); W["logistic"] = w[:896].detach().float()
            off = 1 if k == 1 else 0; nl = 10 - off; it = (FD >= k).nonzero()[:, 0]; cell = (DA[it, k - 1] - off) * nl + DB[it, k - 1] - off; TP = TPL[nl][0]
            def tab(X):
                Mc, cnt = cellmeans(X, cell, nl * nl); assert cnt.min() > 0; M3 = Mc.view(nl, nl, -1); return (M3 - M3.mean(0, keepdim=True)).reshape(nl * nl, -1)
            v = (TP["step"] @ tab(H[it]))[0]; W["averaged"] = v; b_only = torch.zeros(10, device=dev).index_add_(0, DB[tr, k - 1], 2.0 * y[tr].float() - 1); o = {"n_train": len(tr), "acc from b's digit alone": R(((b_only[DB[te, k - 1]] > 0) == NEG[te]).float().mean())}
            for nm, u in W.items():
                u = unit(u); z = H @ u; thr = (z[tr][NEG[tr]].mean() + z[tr][~NEG[tr]].mean()) / 2; q = CP[:, k - 1] @ u; dc = lambda t: t[te][NEG[te]].mean(0) - t[te][~NEG[te]].mean(0); tt = (TP["step"] @ tab(q[it]))[0]
                def f(h): h = h.clone(); x = h[:, 10 + k]; h[:, 10 + k] = x - ((x - mu) @ u)[:, None] * u; return h
                hk = layer_hook(11, f)
                try: La = torch.cat([ld(fwd(ids[te][i:i + 1000])[0]) for i in range(0, len(te), 1000)])
                finally: hk.remove()
                g0 = L0[te][NEG[te]].mean() - L0[te][~NEG[te]].mean(); g1 = La[NEG[te]].mean() - La[~NEG[te]].mean()
                o[nm] = {"acc": R(((z[te] > thr) == NEG[te]).float().mean()), "auc": R(auc(z[te][:, None], NEG[te])[0]), "cos with averaged": R(u @ unit(v)), "gap left when removed": R(g1 / g0), "class": dict(zip(names, TL(dc(q) / dc(z), 4))), "table": dict(zip(names, TL(tt / tt.sum(), 4))), "sum check": R((q.sum(1) - z).abs().max(), 4)}
                b = o[nm]; log(f"wprobe {key} digit {k} {nm}: acc {b['acc']} auc {b['auc']} cos {b['cos with averaged']} gap left {b['gap left when removed']} | table: " + " ".join(f"{n_} {x_:.2f}" for n_, x_ in b["table"].items() if abs(x_) >= .015) + " | class: " + " ".join(f"{n_} {x_:.2f}" for n_, x_ in b["class"].items() if abs(x_) >= .015) + f" | check {b['sum check']}")
            res["models"][key][k] = o
        del X12, CP; torch.cuda.empty_cache()
    dump("wprobe", res)

def stage_knock811():
    """Knock-outs of every head and MLP in layers 8-11 (mean ablation: the output is replaced, at every token, by its average over all prompts at that token). Effect on LD, 4-digit minus 4-digit."""
    rows = cmp_rows(50 if SMOKE else 500, 0); N = len(rows); T = lambda f: torch.tensor([f(r) for r in rows], device=dev); ids, NEG, FD = T(lambda r: r["ids"]), T(lambda r: r["neg"]).bool(), T(lambda r: r["fd"]); C.attn_from = 23; LL = range(8, 12)
    res = {"n": N, "n_neg": int(NEG.sum()), "cols": "LD neg, LD pos, '-' rate neg, '-' rate pos, s.e. of the paired LD change neg, pos; by_k: LD neg, LD pos per deciding digit 1..4", "models": {}}
    conds = {"none": []}
    for l in LL:
        for h in range(NH): conds[f"{l}.{h}"] = [("h", l, h)]
        conds[f"MLP {l}"] = [("m", l)]; conds[f"attention {l}"] = [("h", l, h) for h in range(NH)]
    ah = [("h", l, h) for l in LL for h in range(NH)]; tri = [("h", 8, 7), ("h", 9, 11), ("h", 10, 2)]
    conds.update({"8.7+9.11+10.2": tri, "all heads 8-11": ah, "all heads 8-11 but those three": [c for c in ah if c not in tri], "MLPs 9-11": [("m", l) for l in (9, 10, 11)], "MLPs 8-11": [("m", l) for l in LL], "all of layers 8-11": ah + [("m", l) for l in LL]})
    for key in ("base", "G6"):
        set_model(key); mz = {l: 0 for l in LL}; mm = {l: 0 for l in LL}
        for i in range(0, N, 500):
            c = cache_run(ids[i:i + 500])
            for l in LL: mz[l] = mz[l] + c["z"][l].double().sum(0) / N; mm[l] = mm[l] + c["mlp"][l].double().sum(0) / N
        mz = {l: v.float()[None] for l, v in mz.items()}; mm = {l: v.float()[None] for l, v in mm.items()}; o = {}
        for name, cs in conds.items():
            Ls, As = [], []
            for i in range(0, N, 1000):
                b = ids[i:i + 1000]; B = len(b); zp = {}; ml = []
                for c in cs:
                    if c[0] == "h": zp.setdefault(c[1], []).append((HS(c[2]), None, mz[c[1]].expand(B, -1, -1)))
                    else: ml.append((c[1], None, mm[c[1]].expand(B, -1, -1)))
                L, A = run_with(b, mlp=ml, zp=zp); Ls.append(L); As.append(A == MINUS)
            L, A = torch.cat(Ls), torch.cat(As).float()
            if name == "none": L0 = L
            d = L - L0; o[name] = [R(L[NEG].mean()), R(L[~NEG].mean()), R(A[NEG].mean()), R(A[~NEG].mean()), R(d[NEG].std() / NEG.sum() ** 0.5), R(d[~NEG].std() / (~NEG).sum() ** 0.5)]
            o[name].append([[R(L[NEG & (FD == k)].mean()), R(L[~NEG & (FD == k)].mean())] for k in range(1, 5)])
            if len(cs) != 1 or max(abs(o[name][0] - o["none"][0]), abs(o[name][1] - o["none"][1])) > .4: log(f"knock811 {key} {name}: {o[name]}")
        res["models"][key] = o
    dump("knock811", res)

def stage_avgctrl():
    """Controls for the averaging method of stage cmp (direction = contrast on the cell means at b_k after layer 11). For true, wrong and nonsense labels f(a_k, b_k): (1) cross-validated share of the table
    along the label, alone and after equal, step and the base-10 clock; (2) does a direction fitted on half of the digit pairs give the label on the other half; (3) LD gap left when the direction is removed."""
    rows = cmp_rows(200 if SMOKE else 3000, 60 if SMOKE else 1200); N = len(rows); T = lambda f: torch.tensor([f(r) for r in rows], device=dev); rng = np.random.default_rng(0)
    DA, DB, FD, NEG, ids = T(lambda r: r["da"]), T(lambda r: r["db"]), T(lambda r: r["fd"]), T(lambda r: r["neg"]).bool(), T(lambda r: r["ids"]); half = torch.rand(N, generator=torch.Generator().manual_seed(7)).to(dev) < .5
    x, y = np.meshgrid(np.arange(10), np.arange(10), indexing="ij"); d = y - x; wave = lambda t, P: [np.cos(2 * np.pi * t / P), np.sin(2 * np.pi * t / P)]; NR = 5 if SMOKE else 20
    LB = {"smaller or larger": [np.sign(d)], "equal": [d == 0]}; LB.update({f"clock base {P}": wave(d, P) for P in (6, 7, 8, 9, 10, 11, 12, 14)})
    LB.update({"a+b > 9": [x + y > 9], "clock of a+b, base 10": wave(x + y, 10), "clock of a+b, base 8": wave(x + y, 8), "a is prime": [np.isin(x, (2, 3, 5, 7))], "a*b divisible by 3": [(x * y) % 3 == 0]})
    for i in range(NR):
        p = rng.permutation(10); LB[f"random +1/-1 {i}"] = [rng.choice([-1, 1], (10, 10))]; LB[f"shuffled digits {i}"] = [np.sign(p[y] - p[x])]; q = rng.permutation(19); LB[f"random function of b-a {i}"] = [rng.standard_normal(19)[d + 9]]
    LB = {k: [np.asarray(t, float) for t in v] for k, v in LB.items()}
    def orth(ts, against=None):      # orthonormal label tables with the b_k-only part removed
        M = np.stack([(t - t.mean(0)).ravel() for t in ts], 1)
        if against is not None: M = M - against @ (against.T @ M)
        U, S, _ = np.linalg.svd(M, full_matrices=False); return U[:, S > 1e-6]
    es = LB["equal"] + LB["smaller or larger"]; known = orth(es); known10 = orth(es + LB["clock base 10"]); known8 = orth(es + LB["clock base 8"]); res = {"n": N, "models": {}}
    for key in ("G6",):
        set_model(key); X = torch.zeros(N, 4, 896, device=dev); L0 = torch.zeros(N, device=dev)
        for i in range(0, N, 1000): lg, hid = fwd(ids[i:i + 1000], hs=True); X[i:i + 1000] = hid[12][:, 11:15]; L0[i:i + 1000] = ld(lg); del hid
        res["models"][key] = {}
        for k in (2, 3, 4):
            H = X[:, k - 1]; sel = FD >= k; cell = DA[:, k - 1] * 10 + DB[:, k - 1]; tabs = []
            def raw(m): M, c = cellmeans(H[m], cell[m], 100); assert c.min() > 0; return M.double().cpu().numpy()
            demean = lambda M: (M.reshape(10, 10, -1) - M.reshape(10, 10, -1).mean(0)).reshape(100, -1)
            Mf = raw(sel & half); R1, R2 = demean(Mf), demean(raw(sel & ~half)); tot = (R1 * R2).sum(); share = lambda B: float(((B.T @ R1) * (B.T @ R2)).sum() / tot)
            splits = []
            for s in range(10 if SMOKE else 40): m = np.zeros((10, 10), bool); [m.__setitem__((rng.permutation(10)[:5], j), True) for j in range(10)]; splits.append(m)
            cz = lambda t, m: np.where(m[..., None] if t.ndim == 3 else m, t - (t * (m[..., None] if t.ndim == 3 else m)).sum(0) / 5, 0)      # centre inside each b digit over the chosen pairs only
            te = (FD == k) & ~half; g0 = (L0[te & NEG].mean() - L0[te & ~NEG].mean()).item(); mu = H[(FD == k) & half].mean(0); it = te.nonzero()[:, 0]
            def removed(D):
                Q = torch.linalg.qr(torch.tensor(D.T, device=dev, dtype=torch.float32))[0]
                def f(h): h = h.clone(); z = h[:, 10 + k]; h[:, 10 + k] = z - ((z - mu) @ Q) @ Q.T; return h
                hk = layer_hook(11, f)
                try: L = torch.cat([ld(fwd(ids[it[i:i + 1000]])[0]) for i in range(0, len(it), 1000)])
                finally: hk.remove()
                return R((L[NEG[it]].mean() - L[~NEG[it]].mean()).item() / g0)
            step = (orth(LB["smaller or larger"]).T @ R1); su = step / np.linalg.norm(step); o = {}
            for nm, ts in LB.items():
                B = orth(ts); D = B.T @ R1; fit, out = [], []
                for m in splits:
                    lab = np.stack([cz(t, m).ravel() for t in ts], 1); W = np.linalg.lstsq(lab, cz(Mf.reshape(10, 10, -1), m).reshape(100, -1), rcond=None)[0]; P = np.linalg.pinv(W)
                    for mm, acc in ((m, fit), (~m, out)):
                        pr = cz(Mf.reshape(10, 10, -1), mm).reshape(100, -1) @ P; tr = np.stack([cz(t, mm).ravel() for t in ts], 1); acc.append((pr * tr).sum() / np.sqrt((pr ** 2).sum() * (tr ** 2).sum()))
                Dn = D - (D @ su.T) @ su; o[nm] = {"dims": B.shape[1], "size": R(np.linalg.norm(D), 3), "share": R(share(B), 4), "share after equal, step": R(share(orth(ts, known)), 4) if nm not in ("equal", "smaller or larger") else None,
                    "share after equal, step, clock 10": R(share(orth(ts, known10)), 4) if nm not in ("equal", "smaller or larger", "clock base 10") else None, "r fitted pairs": R(np.mean(fit)), "r new pairs": R(np.mean(out)), "r new pairs sd": R(np.std(out)), "gap left": removed(D),
                    "gap left, step kept": removed(Dn) if nm != "smaller or larger" else None}
                if nm == "clock base 10": o[nm]["share after equal, step, clock 8"] = R(share(orth(ts, known8)), 4)
            res["models"][key][k] = o
            grp = {}; [grp.setdefault(re.sub(r" \d+$", "", nm) if nm.startswith(("random", "shuffled")) else nm, []).append(v) for nm, v in o.items()]
            for nm, vs in grp.items(): log(f"avgctrl {key} digit {k} {nm}: " + ", ".join(f"{c} {np.mean([v[c] for v in vs]):.3f}" + (f" [{min(v[c] for v in vs):.3f} {max(v[c] for v in vs):.3f}]" if len(vs) > 1 else "") for c in vs[0] if vs[0][c] is not None))
    dump("avgctrl", res)

for st in STAGES:
    log("=== stage", st); {"beh": stage_beh, "probe": stage_probe, "patch": stage_patch, "weights": stage_weights, "follow": stage_follow, "shift": stage_shift, "cmp": stage_cmp, "ptr": stage_ptr, "fill": stage_fill, "wprobe": stage_wprobe, "knock811": stage_knock811, "avgctrl": stage_avgctrl}[st](); set_model("base")
log("ALL DONE")
