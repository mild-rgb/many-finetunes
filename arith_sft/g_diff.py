"""Which differences between the shared updates G at 3, 6, 12, 25 and 50 steps carry the differences in arithmetic accuracy.

G at s steps is the plain mean of (alpha / r) B_i A_i over the LoRAs trained for s steps: one dense [out, in] matrix per
module, added to the base weights at scale 1 (as in eval_g.py; no random A is involved anywhere). Every experiment here
builds some mixture of the five G's, adds it to the base model and scores it with the eval of eval_g.py (all 2,000
validation questions, fp32, no system prompt, prefill "The answer is ", plain greedy argmax for 10 new tokens).

Stages (python g_diff.py OUT stage [stage ...]; "all" runs them in this order):
  build     mean update per step count from the adapters, kept as an even-seed half and an odd-seed half (cached on disk)
  base      the base model and the five G's (must reproduce eval_g.py), with the model's answers saved
  path      points on straight lines between G's, beyond them, and single "legs" (G_b - G_a) added or removed
  size      direction of one G with the per-module size of another; the part of G_s along G_50 and the rest
  swap      take some modules (a layer type, a layer, a group) from one G and the rest from another
  spectrum  singular values of the G's, how the directions of G_50 grow with steps, noise check with the two halves
  lowrank   the top-k singular directions of a G, or of a difference between two G's, added or removed
  ig        integrated gradients of the answer loss along the path between two G's: one number per module and per
            singular direction saying how much of the loss change it accounts for (on 2,000 training questions)
  isolate   causal check of ig: add only the top-ranked modules / directions of a difference and score the result
  extra     (not in "all") the causal check with modules ranked by size; the minus sign measured as a logit margin

Besides accuracy every evaluation records the teacher-forced loss of the right answer (-log P of the tokens of "ANS.",
tokenised on their own as in training) and whether each output was negative.

Outputs in OUT: results.jsonl (one line per evaluated model: accuracy, per-question bits, loss per group), preds.json,
gg.json (noise-corrected inner products per module), spectrum.json, ig.json, log.txt.
Env: ADAPTERS (folder with steps03/ steps06/ steps12/ steps25/ many190/ steps50_extra/), ARITH_DATA (val.jsonl, train.jsonl),
GD_CACHE (halves and SVDs), SMOKE=1 (200 questions, 3 evaluations per stage, to test the code), GD_UPLOAD=repo:path.
"""
import os, sys, json, re, time
import numpy as np, torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers; transformers.logging.set_verbosity_error()

OUT = sys.argv[1]; STAGES = sys.argv[2:]
ALL = ["build", "base", "path", "size", "swap", "spectrum", "lowrank", "ig", "isolate"]
if STAGES == ["all"]: STAGES = ALL
DATA = os.environ.get("ARITH_DATA", "/content/arith_sft")
ROOT = os.environ.get("ADAPTERS", "/content/hfdl")
CACHE = os.environ.get("GD_CACHE", "/content/gd_cache")
SMOKE = bool(os.environ.get("SMOKE"))
MID = "Qwen/Qwen2.5-0.5B-Instruct"
STEPS = [3, 6, 12, 25, 50]
NLORA = {3: 350, 6: 294, 12: 231, 25: 199, 50: 200}
KSVD, KCOMP, IG_T, IG_N = 128, 64, 16, 2000
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
T0 = time.time()
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
def upload():
    if not os.environ.get("GD_UPLOAD"): return
    try:
        from huggingface_hub import HfApi
        repo, path = os.environ["GD_UPLOAD"].split(":")
        HfApi().upload_folder(repo_id=repo, folder_path=OUT, path_in_repo=path, allow_patterns=["*.json", "*.jsonl", "*.txt"],
                              commit_message="g_diff: results so far")
        log("uploaded")
    except Exception as e: log("UPLOAD FAILED", repr(e)[:300])

# ------------------------------------------------------------------ model and eval (the setup of eval_g.py)
tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).cuda().eval()
for p in model.parameters(): p.requires_grad_(False)
val = [json.loads(l) for l in open(f"{DATA}/val.jsonl")]
if SMOKE: val = val[:200]
T = lambda s: tok(s, add_special_tokens=False)["input_ids"]
PROMPT = lambda r: f"<|im_start|>user\n{r['messages'][0]['content']}<|im_end|>\n<|im_start|>assistant\nThe answer is "
ex = [T(PROMPT(r)) for r in val]
BS = 1000; batches = []
for i in range(0, len(ex), BS):                          # left padded, built once
    ch = ex[i:i + BS]; n = max(len(e) for e in ch)
    ids = torch.full((len(ch), n), tok.pad_token_id); att = torch.zeros((len(ch), n), dtype=torch.long)
    for b, e in enumerate(ch): ids[b, n - len(e):] = torch.tensor(e); att[b, n - len(e):] = 1
    batches.append((ids.cuda(), att.cuda()))
def parse(s):
    m = re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",", "")) if m else None
def run():
    ok, pred = [], []; i = 0
    for ids, att in batches:
        B = ids.shape[0]
        out = model.model(input_ids=ids, attention_mask=att, use_cache=True); past = out.past_key_values
        nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1); gen = [nxt]; a = att
        for _ in range(9):
            a = torch.cat([a, torch.ones((B, 1), dtype=torch.long, device="cuda")], 1)
            out = model.model(input_ids=nxt[:, None], attention_mask=a, past_key_values=past, use_cache=True); past = out.past_key_values
            nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1); gen.append(nxt)
        g = torch.stack(gen, 1).cpu()
        for b in range(B):
            p = parse(tok.decode(g[b], skip_special_tokens=True)); pred.append(p); ok.append(p == val[i + b]["ans"])
        i += B
    return np.array(ok), pred

# teacher-forced loss of the right answer: prompt + tokens of "ANS." (tokenised on their own, as train_many.py does)
GROUPS = ["add", "sub_pos", "sub_neg", "mul", "div"]
def grp(r): return {"+": "add", "*": "mul", "/": "div"}.get(r["op"]) or ("sub_neg" if r["ans"] < 0 else "sub_pos")
def tf_batches(rows, bs=250):
    P = [T(PROMPT(r)) for r in rows]; A = [T(f"{r['ans']}.") for r in rows]; out = []
    for i in range(0, len(rows), bs):
        p, a = P[i:i + bs], A[i:i + bs]; n = max(len(x) + len(y) for x, y in zip(p, a)); La = max(len(y) for y in a)
        ids = torch.full((len(p), n), tok.pad_token_id); att = torch.zeros((len(p), n), dtype=torch.long)
        m = torch.zeros((len(p), La), dtype=torch.bool)
        for b, (x, y) in enumerate(zip(p, a)):
            s = x + y; ids[b, n - len(s):] = torch.tensor(s); att[b, n - len(s):] = 1; m[b, La - len(y):] = True
        out.append((ids.cuda(), att.cuda(), m.cuda(), La))
    return out
def tf_nll(tb):
    """Per question: -log P(answer tokens), summed over the tokens of "ANS."."""
    res = []
    for ids, att, m, La in tb:
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, -La - 1:-1]
        lp = torch.log_softmax(model.lm_head(h[m]).float(), -1).gather(1, ids[:, -La:][m][:, None])[:, 0]
        row = torch.arange(ids.shape[0], device="cuda")[:, None].expand(-1, La)[m]
        res.append(torch.zeros(ids.shape[0], device="cuda").index_add_(0, row, -lp))
    return torch.cat(res)
val_tf = tf_batches(val); val_grp = np.array([grp(r) for r in val])

ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
TYPES = ["q", "k", "v", "o", "gate", "up", "down"]
NL = len(model.model.layers)
names = [f"layers.{l}.{t}" for l in range(NL) for t in ORDER]
LAYER = {n: int(n.split(".")[1]) for n in names}; TYPE = {n: n.split(".")[-1].replace("_proj", "") for n in names}
def mod(n):
    m = model.model
    for p in n.split("."): m = getattr(m, p)
    return m
W0 = {n: mod(n).weight.detach().clone() for n in names}
def set_weights(fn):
    """W = W0 + fn(name); fn returning None (or fn None) leaves the base weight."""
    for n in names:
        d = fn(n) if fn is not None else None
        mod(n).weight.copy_(W0[n] if d is None else W0[n] + d)

done = set()
if os.path.exists(f"{OUT}/results.jsonl"):
    done = {json.loads(l)["key"] for l in open(f"{OUT}/results.jsonl")}
fout = open(f"{OUT}/results.jsonl", "a")
PREDS = json.load(open(f"{OUT}/preds.json")) if os.path.exists(f"{OUT}/preds.json") else {}
stage_count = [0]
def ev(key, fn, extra=None, preds=False):
    """Score base + fn(module) and append one line to results.jsonl. Skips keys already there."""
    if key in done: return
    if SMOKE:
        stage_count[0] += 1
        if stage_count[0] > 3: return
    set_weights(fn); ok, pred = run(); nll = tf_nll(val_tf).cpu().numpy().astype(np.float64)
    r = {"key": key, "acc": float(ok.mean()), "nll": float(nll.mean()), "p": float(np.exp(-nll).mean()),
         "bits": np.packbits(ok).tobytes().hex(), "negbits": np.packbits([p is not None and p < 0 for p in pred]).tobytes().hex(),
         "acc_g": {g: float(ok[val_grp == g].mean()) for g in GROUPS if (val_grp == g).any()},
         "nll_g": {g: float(nll[val_grp == g].mean()) for g in GROUPS if (val_grp == g).any()}}
    if extra: r.update(extra)
    fout.write(json.dumps(r) + "\n"); fout.flush(); done.add(key)
    if preds: PREDS[key] = pred; json.dump(PREDS, open(f"{OUT}/preds.json", "w"))
    log(f"{key:44s} acc {ok.mean():.4f} | " + " ".join(f"{g} {r['acc_g'].get(g, float('nan')):.3f}" for g in GROUPS) + f" | nll {nll.mean():.3f}")

# ------------------------------------------------------------------ build: the mean updates, as two halves
def adapter_path(s, k):
    if s == 50: return f"{ROOT}/many190/lora_{k:02d}" if k < 190 else f"{ROOT}/steps50_extra/lora_{k:02d}"
    return f"{ROOT}/steps{s:02d}/lora_{k:02d}"
def build():
    for s in STEPS:
        if os.path.exists(f"{CACHE}/half_s{s}_1.pt"): continue
        N = NLORA[s]; cfg = json.load(open(f"{adapter_path(s, 0)}/adapter_config.json")); scale = cfg["lora_alpha"] / cfg["r"]
        ads = [load_file(f"{adapter_path(s, k)}/adapter_model.safetensors") for k in range(N)]
        hs = [list(range(0, N, 2)), list(range(1, N, 2))]; half = [{}, {}]
        for n in names:
            A = torch.stack([ad[f"base_model.model.model.{n}.lora_A.weight"] for ad in ads]).cuda().float()      # [N, r, in]
            B = torch.stack([ad[f"base_model.model.model.{n}.lora_B.weight"] for ad in ads]).cuda().float()      # [N, out, r]
            for q, h in enumerate(hs):
                half[q][n] = (scale / len(h) * (B[h].permute(1, 0, 2).reshape(B.shape[1], -1) @ A[h].reshape(-1, A.shape[2]))).cpu()
        torch.save(half[0], f"{CACHE}/half_s{s}_0.pt"); torch.save(half[1], f"{CACHE}/half_s{s}_1.pt")
        del ads, half; log(f"steps {s}: halves of the mean update of {N} LoRAs built")

H, G = {}, {}
def load_g():
    """H[s][q][n]: half-means on the CPU. G[s][n]: mean of all LoRAs, on the GPU."""
    if G: return
    for s in STEPS:
        H[s] = [torch.load(f"{CACHE}/half_s{s}_{q}.pt") for q in range(2)]
        n0, n1 = (NLORA[s] + 1) // 2, NLORA[s] // 2
        G[s] = {n: ((n0 * H[s][0][n] + n1 * H[s][1][n]) / (n0 + n1)).cuda() for n in names}
    log("G's loaded")
def Z(s, n): return G[s][n] if s else 0.0                 # step count 0 = the base model
def diff(a, b): return lambda n: Z(b, n) - Z(a, n)

GG = {}
def load_gg():
    """Inner products between G's per module with the noise taken out: <even half of one, odd half of the other>."""
    if GG: return
    f = f"{OUT}/gg.json"
    if os.path.exists(f): GG.update(json.load(open(f))["gg"]); return
    for i, s in enumerate(STEPS):
        for t in STEPS[i:]:
            v = []
            for n in names:
                e1, o1, e2, o2 = (x[n].cuda().double() for x in (H[s][0], H[s][1], H[t][0], H[t][1]))
                v.append((0.5 * ((e1 * o2).sum() + (o1 * e2).sum())).item())
            GG[f"{s},{t}"] = v
    json.dump({"names": names, "steps": STEPS, "gg": GG, "mean_sq": {str(s): [(G[s][n].double() ** 2).sum().item() for n in names] for s in STEPS}},
              open(f, "w"))
    log("gg written")
def gg(s, t, n): return GG[f"{min(s, t)},{max(s, t)}"][names.index(n)]

# ------------------------------------------------------------------ SVD cache
SV = {}
def svd_of(tag, fn):
    """Top-KSVD singular triplets per module of the matrix fn(name): SV[tag][n] = (U [out,k], S [all], V [in,k])."""
    if tag in SV: return SV[tag]
    f = f"{CACHE}/svd_{tag}.pt"
    if os.path.exists(f): SV[tag] = {n: tuple(x.cuda() for x in v) for n, v in torch.load(f).items()}; return SV[tag]
    t = time.time(); d = {}
    for n in names:
        U, S, Vh = torch.linalg.svd(fn(n), full_matrices=False)
        d[n] = (U[:, :KSVD].contiguous(), S, Vh[:KSVD].T.contiguous())
    torch.save({n: tuple(x.cpu() for x in v) for n, v in d.items()}, f); SV[tag] = d
    log(f"svd {tag}: {time.time() - t:.0f} s"); return d
def top(tag, n, k=None, idx=None):
    """Sum of singular directions of the cached SVD `tag` for module n: the first k, or those in idx."""
    U, S, V = SV[tag][n]
    if idx is None: idx = slice(0, min(k, U.shape[1]))
    return (U[:, idx] * S[:KSVD][idx]) @ V[:, idx].T

# ------------------------------------------------------------------ stages
def st_base():
    ev("base", None, preds=True)
    for s in STEPS: ev(f"G{s}", lambda n: G[s][n], {"steps": s}, preds=True)

def line(a, b, t): return lambda n: (1 - t) * Z(a, n) + t * Z(b, n)
def st_path():
    for t in [0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1.25, 1.5]: ev(f"line|3>50|t={t:g}", line(3, 50, t), {"a": 3, "b": 50, "t": t})
    for a, b in [(3, 6), (6, 12), (12, 25), (25, 50)]:
        for t in [0.25, 0.5, 0.75, 1.5, 2.0, 3.0]: ev(f"line|{a}>{b}|t={t:g}", line(a, b, t), {"a": a, "b": b, "t": t})
    for a, b in [(3, 6), (6, 12), (12, 25), (25, 50), (3, 50), (6, 50), (12, 50)]:     # a leg on its own
        ev(f"inc|{a}>{b}", diff(a, b), {"a": a, "b": b})
    for a, b in [(3, 6), (6, 12), (12, 25), (25, 50)]:                                 # G50 without one leg
        ev(f"drop|{a}>{b}", lambda n: G[50][n] - (G[b][n] - G[a][n]), {"a": a, "b": b})

def st_size():
    nrm = {s: {n: G[s][n].norm() for n in names} for s in STEPS}
    for s in STEPS:
        for t in STEPS:
            if s != t: ev(f"dirsize|dir={s}|size={t}", lambda n: G[s][n] * (nrm[t][n] / nrm[s][n]), {"dir": s, "size": t})
    for s in [3, 6, 12, 25]:
        a = {n: gg(s, 50, n) / gg(50, 50, n) for n in names}                           # G_s = a G_50 + rest, per module
        b = {n: gg(s, 50, n) / gg(s, s, n) for n in names}                             # G_50 = b G_s + new, per module
        ev(f"par|{s}", lambda n: a[n] * G[50][n], {"steps": s})
        ev(f"perp|{s}", lambda n: G[s][n] - a[n] * G[50][n], {"steps": s})
        ev(f"G50+perp|{s}", lambda n: G[50][n] + G[s][n] - a[n] * G[50][n], {"steps": s})
        ev(f"new|{s}", lambda n: G[50][n] - b[n] * G[s][n], {"steps": s})
        ev(f"old|{s}", lambda n: b[n] * G[s][n], {"steps": s})

SELS = {}
for i, t in enumerate(TYPES): SELS[f"T={t}"] = (lambda n, t=t: TYPE[n] == t)
SELS["T=attn"] = lambda n: TYPE[n] in "qkvo"; SELS["T=mlp"] = lambda n: TYPE[n] in ("gate", "up", "down")
SELS["T=qk"] = lambda n: TYPE[n] in "qk"; SELS["T=vo"] = lambda n: TYPE[n] in "vo"; SELS["T=gateup"] = lambda n: TYPE[n] in ("gate", "up")
for l in range(NL): SELS[f"L={l}"] = (lambda n, l=l: LAYER[n] == l)
for k in [4, 8, 12, 16, 20]: SELS[f"L<{k}"] = (lambda n, k=k: LAYER[n] < k)
THIRD = {f"T={t},L={a}-{a + 7}": (lambda n, t=t, a=a: TYPE[n] == t and a <= LAYER[n] < a + 8) for t in TYPES for a in (0, 8, 16)}
def st_swap():
    for lo, hi in [(3, 50), (3, 6), (6, 50)]:
        for tag, sel in SELS.items():
            ev(f"swap|{lo}>{hi}|in|{tag}", lambda n: G[hi][n] if sel(n) else G[lo][n], {"lo": lo, "hi": hi, "sel": tag, "dirn": "in"})
            ev(f"swap|{lo}>{hi}|out|{tag}", lambda n: G[lo][n] if sel(n) else G[hi][n], {"lo": lo, "hi": hi, "sel": tag, "dirn": "out"})
    for lo, hi in [(3, 50), (3, 6)]:
        for tag, sel in THIRD.items():
            ev(f"swap|{lo}>{hi}|in|{tag}", lambda n: G[hi][n] if sel(n) else G[lo][n], {"lo": lo, "hi": hi, "sel": tag, "dirn": "in"})

def st_spectrum():
    """No model runs. Singular values of each G; reliability of singular directions across the two halves; how the
    directions of G_50 grow with steps; how much of each G lies inside the top-k subspace of another."""
    f = f"{OUT}/spectrum.json"
    if os.path.exists(f) and not SMOKE: return
    KS = [1, 2, 4, 8, 16, 32, 64, 128]
    res = {"names": names, "ks": KS, "svals": {}, "energy": {}, "reliab": {}, "growth": {}, "capture": {}}
    for s in STEPS:
        res["svals"][str(s)] = []; res["energy"][str(s)] = []
        for n in (names[:14] if SMOKE else names):
            S = torch.linalg.svdvals(G[s][n]); res["svals"][str(s)].append(S[:KCOMP].tolist()); res["energy"][str(s)].append((S.double() ** 2).sum().item())
    log("spectrum: singular values done")
    def halfmat(tag, q, n):                               # tag "50" -> half q of G_50; "3>50" -> half q of G_50 - G_3
        if ">" in tag: a, b = (int(x) for x in tag.split(">")); return (H[b][q][n] - H[a][q][n]).cuda()
        return H[int(tag)][q][n].cuda()
    for tag in ["3", "6", "50", "3>6", "3>50"]:
        res["reliab"][tag] = []                           # u_i^T X_odd v_i / s_i for the SVD of X_even: 1 = real, 0 = noise
        if tag in ("3", "50"): res["growth"][tag] = {str(s): [] for s in STEPS}; res["capture"][tag] = {str(s): [] for s in STEPS}
        for n in (names[:14] if SMOKE else names):
            U, S, Vh = torch.linalg.svd(halfmat(tag, 0, n), full_matrices=False); k = min(KSVD, S.shape[0])
            U, V = U[:, :k], Vh[:k].T
            res["reliab"][tag].append((((halfmat(tag, 1, n) @ V) * U).sum(0) / S[:k])[:KCOMP].tolist())
            if tag in ("3", "50"):                        # basis: even half of G_tag; measured on the odd halves of every G_s
                for s in STEPS:
                    Cm = U.T @ H[s][1][n].cuda() @ V       # [k, k] coefficients of odd-half G_s in that basis
                    res["growth"][tag][str(s)].append(torch.diagonal(Cm)[:KCOMP].tolist())
                    res["capture"][tag][str(s)].append([(Cm[:kk, :kk].double() ** 2).sum().item() / gg(s, s, n) for kk in KS])
        log(f"spectrum: {tag} done")
    json.dump(res, open(f, "w"))

def st_lowrank():
    KS = [1, 2, 4, 8, 16, 32, 64, 128]
    for s in [3, 6, 50]: svd_of(f"G{s}", lambda n: G[s][n])
    svd_of("D3>50", diff(3, 50)); svd_of("D3>6", diff(3, 6))
    for s in [50, 3, 6]:
        for k in KS: ev(f"rank|G{s}|top{k}", lambda n: top(f"G{s}", n, k), {"steps": s, "k": k})
    for k in KS: ev(f"rank|G50|drop{k}", lambda n: G[50][n] - top("G50", n, k), {"steps": 50, "k": k})
    for a, b in [(3, 50), (3, 6)]:
        for k in KS: ev(f"addtop|{a}>{b}|k={k}", lambda n: G[a][n] + top(f"D{a}>{b}", n, k), {"a": a, "b": b, "k": k})
        for k in KS: ev(f"addrest|{a}>{b}|k={k}", lambda n: G[b][n] - top(f"D{a}>{b}", n, k), {"a": a, "b": b, "k": k})
    def transplant(vec, valt):                            # top-128 directions of G_vec with the singular values of G_valt
        def fn(n):
            U, S, V = SV[f"G{vec}"][n]; S2 = SV[f"G{valt}"][n][1]; k = U.shape[1]
            return G[vec][n] + (U * (S2[:k] - S[:k])) @ V.T
        return fn
    for vec, valt in [(3, 50), (50, 3), (6, 50), (50, 6), (3, 6), (6, 3)]:
        ev(f"transplant|vec={vec}|val={valt}", transplant(vec, valt), {"vec": vec, "val": valt})
    def proj(s, basis, k, comp):                          # part of G_s inside the top-k row and column spaces of G_basis
        def fn(n):
            U, _, V = SV[f"G{basis}"][n]; U, V = U[:, :k], V[:, :k]
            Pm = U @ (U.T @ G[s][n] @ V) @ V.T
            return G[s][n] - Pm if comp else Pm
        return fn
    for s, basis in [(3, 50), (6, 50), (50, 3), (50, 6)]:
        for k in [16, 64, 128]:
            ev(f"proj|G{s}|in G{basis} top{k}", proj(s, basis, k, False), {"steps": s, "basis": basis, "k": k})
            ev(f"proj|G{s}|outside G{basis} top{k}", proj(s, basis, k, True), {"steps": s, "basis": basis, "k": k})

IG_PATHS = [(0, 3), (3, 6), (6, 12), (12, 25), (25, 50), (3, 50), (0, 50)]
IG_SVD = {(0, 3): "G3", (3, 6): "D3>6", (3, 50): "D3>50", (0, 50): "G50"}
def st_ig():
    """Integrated gradients along W(t) = W0 + G_a + t (G_b - G_a). For module m:  attr_m = integral of <dL/dW_m, D_m> dt,
    and the attr_m add up to L(G_b) - L(G_a). The same with D_m replaced by one singular direction s_i u_i v_i^T of it.
    L = mean over questions of -log P(right answer), on IG_N training questions the validation set does not contain."""
    f = f"{OUT}/ig.json"
    res = json.load(open(f)) if os.path.exists(f) else {}
    rows = [json.loads(l) for l in open(f"{DATA}/train.jsonl")][-IG_N:]
    if SMOKE: rows = rows[:200]
    tb = {g: tf_batches([r for r in rows if grp(r) == g], 64) for g in GROUPS}       # small batches: the backward pass keeps every activation
    ng = {g: sum(grp(r) == g for r in rows) for g in GROUPS}
    W = {n: mod(n).weight for n in names}
    def loss_at(fn):
        set_weights(fn); return {g: tf_nll(tb[g]).mean().item() for g in GROUPS}
    for a, b in ([(3, 6), (3, 50)] if SMOKE else IG_PATHS):
        key = f"{a}>{b}"
        if key in res: continue
        D = diff(a, b); tag = IG_SVD.get((a, b))
        if tag: svd_of(tag, D)
        L0 = loss_at(lambda n: Z(a, n) if a else None); L1 = loss_at(lambda n: Z(b, n))
        am = {g: torch.zeros(len(names), dtype=torch.float64) for g in GROUPS}
        ac = {g: torch.zeros(len(names), KCOMP, dtype=torch.float64) for g in GROUPS}
        TT = 2 if SMOKE else IG_T
        for j in range(TT):
            t = (j + 0.5) / TT; set_weights(lambda n: Z(a, n) + t * D(n))
            for g in GROUPS:
                for n in names: W[n].requires_grad_(True)
                with torch.enable_grad():
                    for bt in tb[g]: (tf_nll([bt]).sum() / ng[g]).backward()
                for i, n in enumerate(names):
                    gr = W[n].grad; am[g][i] += (gr * D(n)).sum().item() / TT
                    if tag:
                        U, S, V = SV[tag][n]; k = min(KCOMP, U.shape[1])
                        ac[g][i, :k] += (((gr @ V[:, :k]) * U[:, :k]).sum(0) * S[:k]).double().cpu() / TT
                    W[n].grad = None; W[n].requires_grad_(False)
        res[key] = {"n": ng, "L0": L0, "L1": L1, "mod": {g: am[g].tolist() for g in GROUPS}}
        if tag: res[key]["comp"] = {g: ac[g].tolist() for g in GROUPS}; res[key]["svd"] = tag
        json.dump(res, open(f, "w"))
        log(f"ig {key}: " + " ".join(f"{g} dL {L1[g] - L0[g]:+.3f} (sum of attributions {am[g].sum().item():+.3f})" for g in GROUPS))

def st_isolate():
    """Add to G_lo only the modules (or singular directions) of G_hi - G_lo that integrated gradients ranks highest, and
    score the result. Controls: the lowest-ranked ones, random ones, and (for directions) the largest singular values."""
    ig = json.load(open(f"{OUT}/ig.json")); rng = np.random.default_rng(0)
    for lo, hi, groups in [(3, 50, None), (3, 6, None), (3, 6, ["sub_neg"])]:
        r = ig[f"{lo}>{hi}"]; gs = groups or GROUPS; ntot = sum(r["n"][g] for g in gs); tag = r["svd"]; svd_of(tag, diff(lo, hi))
        am = sum(np.array(r["mod"][g]) * r["n"][g] / ntot for g in gs)                 # [168] change of the loss due to each module
        ac = sum(np.array(r["comp"][g]) * r["n"][g] / ntot for g in gs)                # [168, 64]
        lab = f"{lo}>{hi}" + ("" if groups is None else "|by=" + "+".join(groups))
        E = np.array([(diff(lo, hi)(n).double() ** 2).sum().item() for n in names])     # energy of the difference per module
        order = np.argsort(am)                                                         # most helpful (largest loss drop) first
        def mods(idx, how, k):
            S_ = {names[i] for i in idx}
            ev(f"iso|{lab}|mod|{how}|k={k}", lambda n: G[hi][n] if n in S_ else G[lo][n],
               {"lo": lo, "hi": hi, "how": how, "k": k, "energy": float(E[list(idx)].sum() / E.sum()), "attr": float(am[list(idx)].sum() / am.sum()),
                "mods": [names[i] for i in idx]})
        for k in ([2, 4, 8, 16, 32] if groups else [4, 8, 16, 32, 64, 100]):
            mods(order[:k], "top", k)
            if groups is None:
                mods(order[::-1][:k], "bottom", k)
                if k <= 64:
                    for seed in range(2): mods(rng.permutation(len(names))[:k], f"random{seed}", k)
        SVS = np.stack([np.pad(SV[tag][n][1][:KCOMP].cpu().numpy() ** 2, (0, KCOMP - min(KCOMP, SV[tag][n][1].shape[0]))) for n in names])  # [168, 64]
        valid = SVS > 0; flat_attr = np.where(valid, ac, np.inf).ravel(); flat_e = np.where(valid, SVS, -np.inf).ravel()
        pool = np.flatnonzero(valid.ravel())
        def comps(flat_idx, how, k, knock=False):
            sel = {}
            for j in flat_idx: sel.setdefault(names[j // KCOMP], []).append(int(j % KCOMP))
            sel = {n: torch.tensor(sorted(v), device="cuda") for n, v in sel.items()}
            extra = {"lo": lo, "hi": hi, "how": how, "k": k, "energy": float(SVS.ravel()[flat_idx].sum() / E.sum()),
                     "attr": float(ac.ravel()[flat_idx].sum() / am.sum()), "n_modules": len(sel)}
            if knock: ev(f"iso|{lab}|knock|{how}|k={k}", lambda n: G[hi][n] - top(tag, n, idx=sel[n]) if n in sel else G[hi][n], extra)
            else: ev(f"iso|{lab}|comp|{how}|k={k}", lambda n: G[lo][n] + top(tag, n, idx=sel[n]) if n in sel else G[lo][n], extra)
        oa = np.argsort(flat_attr); oe = np.argsort(-flat_e)
        for k in ([8, 32, 128, 512] if groups else [32, 128, 512, 2048, 8192]):
            comps(oa[:k], "top", k)
            if groups is None:
                comps(oe[:k], "largest", k); comps(rng.permutation(pool)[:k], "random", k)
                comps(oa[:k], "top", k, knock=True)

def st_extra():
    """Two follow-ups. (1) Control for the causal check: modules ranked by the size of their difference instead of by
    attribution. (2) The minus sign as a number: at the first answer position, logit of "-" minus the largest digit logit,
    averaged over the questions with a negative answer and over the others, for a set of models (extra.json)."""
    for lo, hi in [(3, 50), (3, 6)]:
        E = np.array([(diff(lo, hi)(n).double() ** 2).sum().item() for n in names]); order = np.argsort(-E)
        for k in [8, 16, 32, 64]:
            S_ = {names[i] for i in order[:k]}
            ev(f"iso|{lo}>{hi}|mod|largest|k={k}", lambda n: G[hi][n] if n in S_ else G[lo][n],
               {"lo": lo, "hi": hi, "how": "largest", "k": k, "energy": float(E[order[:k]].sum() / E.sum()), "attr": float("nan"),
                "mods": [names[i] for i in order[:k]]})
    minus = T("-57.")[0]; digits = [T(f"{d}7.")[0] for d in range(10)]          # first token of a negative / positive answer
    log("minus token:", repr(tok.decode([minus])), "digit tokens:", [tok.decode([d]) for d in digits])
    isneg = torch.tensor([r["ans"] < 0 for r in val]); issub = torch.tensor([r["op"] == "-" for r in val])
    def margin():
        m = []
        for ids, att in batches:
            lg = model.lm_head(model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, -1]).float()
            m.append((lg[:, minus] - lg[:, digits].max(1).values).cpu())
        m = torch.cat(m)
        return {"neg": m[isneg].mean().item(), "sub_pos": m[issub & ~isneg].mean().item(), "other": m[~issub].mean().item(),
                "neg_frac_minus_wins": (m[isneg] > 0).float().mean().item(), "nonneg_frac_minus_wins": (m[~isneg] > 0).float().mean().item()}
    a3 = {n: gg(3, 50, n) / gg(50, 50, n) for n in names}
    cfgs = [("base", None)] + [(f"G{s}", (lambda n, s=s: G[s][n])) for s in STEPS]
    cfgs += [(f"line|3>6|t={t:g}", line(3, 6, t)) for t in (0.25, 0.5, 0.75)]
    cfgs += [("par|3", lambda n: a3[n] * G[50][n]), ("perp|3", lambda n: G[3][n] - a3[n] * G[50][n])]
    cfgs += [(f"inc|{a}>{b}", diff(a, b)) for a, b in [(3, 6), (6, 12), (12, 25), (25, 50)]]
    cfgs += [(f"dirsize|dir=3|size={t}", (lambda n, t=t: G[3][n] * (G[t][n].norm() / G[3][n].norm()))) for t in (6, 12, 25, 50)]
    res = {}
    for key, fn in cfgs:
        set_weights(fn); res[key] = margin(); log(f"margin {key:26s} " + " ".join(f"{k} {v:+.3f}" for k, v in res[key].items()))
    json.dump(res, open(f"{OUT}/extra.json", "w"))

def st_raw():
    """The raw text (10 new tokens) written on the subtraction questions with a negative answer, by the base model and
    the G's, and a count of the first token (raw.json)."""
    import collections
    neg = [i for i, r in enumerate(val) if r["op"] == "-" and r["ans"] < 0]; res = {}
    for key, fn in [("base", None)] + [(f"G{s}", (lambda n, s=s: G[s][n])) for s in STEPS]:
        set_weights(fn); outs = []
        for ids, att in batches:
            B = ids.shape[0]
            out = model.model(input_ids=ids, attention_mask=att, use_cache=True); past = out.past_key_values
            nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1); gen = [nxt]; a = att
            for _ in range(9):
                a = torch.cat([a, torch.ones((B, 1), dtype=torch.long, device="cuda")], 1)
                out = model.model(input_ids=nxt[:, None], attention_mask=a, past_key_values=past, use_cache=True); past = out.past_key_values
                nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1); gen.append(nxt)
            outs += torch.stack(gen, 1).cpu().tolist()
        first = collections.Counter(tok.decode([outs[i][0]]) for i in neg)
        res[key] = {"first_token_on_negative": first.most_common(12), "first_token_on_all": collections.Counter(tok.decode([o[0]]) for o in outs).most_common(12),
                    "examples": [[val[i]["messages"][0]["content"], val[i]["ans"], tok.decode(outs[i])] for i in neg[:40]]}
        log(f"raw {key}: first token on negative-answer questions {first.most_common(6)}")
    json.dump(res, open(f"{OUT}/raw.json", "w"), indent=1)

FN = {"build": build, "base": st_base, "path": st_path, "size": st_size, "swap": st_swap, "spectrum": st_spectrum,
      "lowrank": st_lowrank, "ig": st_ig, "isolate": st_isolate, "extra": st_extra, "raw": st_raw}
for st in STAGES:
    log(f"=== stage {st}")
    stage_count[0] = 0
    if st != "build": load_g(); load_gg()
    FN[st](); upload()
log("ALL DONE")
