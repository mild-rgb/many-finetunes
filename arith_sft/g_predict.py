"""Predict the shared update G at a later step count from the G's at earlier step counts, and test the prediction.

G at s steps is the plain mean of (alpha / r) B_i A_i over the LoRAs trained for s steps (one dense [out, in] matrix per
module, added to the base weights at scale 1, as in eval_g.py and g_diff.py). This script does the weight-space work on a
GPU; the predictors themselves are fitted by g_predict_fit.py from the small statistics file written here.

A predictor is "mode-wise autoregressive over doublings": for one module, with Y_1 the latest known G, Y_2 the one at half
its step count, ...,

    next = sum_j [ U diag(c_1j .. c_kj) U^T + c_rest,j (I - U U^T) ] Y_j ,     j = 1 .. p

where U holds the top-k left singular vectors (output-side modes) of Y_1 itself. k = 0 is a plain scalar recursion
(next = c_1 Y_1 + c_2 Y_2 + ...). The coefficients are shared over all modules, per layer type, per layer or per module.
Applying it twice ("rollouts": 2) predicts two doublings ahead, with the modes of the second step taken from the first
prediction. Every prediction is formed three times: from the even-seed halves, from the odd-seed halves and from the full
means. Inner products are always taken between an even-seed and an odd-seed quantity, so the noise left in the means (and
the noise shared by LoRAs with the same seed at different step counts) does not inflate them.

Stages (python g_predict.py OUT stage [stage ...]):
  build        mean update per step count from the adapters, as an even-seed and an odd-seed half (cached on disk); also,
               per LoRA, its squared size and its inner product with the mean (energy.json)
  base         accuracy of the base model and of every G (for the newest step count also its two halves and 8 single LoRAs)
  stats        modestats_<steps>.json: for every module and every G used as basis, noise-corrected inner products between
               all pairs of G's inside each of the top-16 output modes of the basis, and in total
  apply FILE   FILE is a list of predictor specs (written by g_predict_fit.py). For each: build the prediction, record its
               noise-corrected inner products with itself and with every measured G (pstats_<steps>.json), add it to the
               base model and score it (results.jsonl). Specs already scored are only re-measured.
  save STEP    write G at STEP as G_stepsXXX.safetensors (float16 after dividing by the RMS) and its scales

Env: ADAPTERS (folder with steps03/ ... many190/ steps50_extra/ steps200/), ARITH_DATA (val.jsonl), GP_CACHE, GP_STEPS
(default 3,6,12,25,50), GP_VAL (another question file; use another OUT), GP_NEW (new tokens, default 10), GP_ONLY (apply: only
specs whose name starts with one of these, comma separated), GP_N200 (number of 200-step LoRAs to use, seeds 0..N-1), GP_MOCK=1 (no model: weight-space maths
only, on whatever halves are in the cache; for tests), GP_FAST=1 (stats: totals only, no modes), GP_UPLOAD=repo:path.
"""
import os, sys, json, re, time
import numpy as np, torch
from safetensors.torch import load_file, save_file

OUT = sys.argv[1]; STAGES = sys.argv[2:]
DATA = os.environ.get("ARITH_DATA", "/content/arith_sft")
ROOT = os.environ.get("ADAPTERS", "/content/hfdl")
CACHE = os.environ.get("GP_CACHE", "/content/gp_cache")
STEPS = [int(x) for x in os.environ.get("GP_STEPS", "3,6,12,25,50").split(",")]
NLORA = {3: 350, 6: 294, 12: 231, 25: 199, 50: 200, 200: int(os.environ.get("GP_N200", 0))}
NLORA.update({int(k): v for k, v in json.loads(os.environ.get("GP_NLORA", "{}")).items()})          # for tests
MOCK = bool(os.environ.get("GP_MOCK"))
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MID = "Qwen/Qwen2.5-0.5B-Instruct"
K, SINGLES = 16, 8
TAG = "-".join(str(s) for s in STEPS)
os.makedirs(OUT, exist_ok=True); os.makedirs(CACHE, exist_ok=True)
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
T0 = time.time()
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
def upload():
    if not os.environ.get("GP_UPLOAD"): return
    try:
        from huggingface_hub import HfApi
        repo, path = os.environ["GP_UPLOAD"].split(":")
        HfApi().upload_folder(repo_id=repo, folder_path=OUT, path_in_repo=path, allow_patterns=["*.json", "*.jsonl", "*.txt"],
                              commit_message="g_predict: results so far")
        log("uploaded")
    except Exception as e: log("UPLOAD FAILED", repr(e)[:300])

ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
# ------------------------------------------------------------------ model and eval (the setup of eval_g.py / g_diff.py)
if not MOCK:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import transformers; transformers.logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).cuda().eval()
    for p in model.parameters(): p.requires_grad_(False)
    val = [json.loads(l) for l in open(os.environ.get("GP_VAL", f"{DATA}/val.jsonl"))]       # GP_VAL: another question file, same keys
    NEW = int(os.environ.get("GP_NEW", 10))                  # new tokens generated per question
    T = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    PROMPT = lambda r: f"<|im_start|>user\n{r['messages'][0]['content']}<|im_end|>\n<|im_start|>assistant\nThe answer is "
    ex = [T(PROMPT(r)) for r in val]
    BS = int(os.environ.get("GP_BS", 1000)); batches = []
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
            for _ in range(NEW - 1):
                a = torch.cat([a, torch.ones((B, 1), dtype=torch.long, device="cuda")], 1)
                out = model.model(input_ids=nxt[:, None], attention_mask=a, past_key_values=past, use_cache=True); past = out.past_key_values
                nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1); gen.append(nxt)
            g = torch.stack(gen, 1).cpu()
            for b in range(B):
                p = parse(tok.decode(g[b], skip_special_tokens=True)); pred.append(p); ok.append(p == val[i + b]["ans"])
            i += B
        return np.array(ok), pred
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
    val_tf = tf_batches(val); val_grp = np.array([grp(r) for r in val]); val_lvl = np.array([str(r.get("level", "")) for r in val])
    val_suite = np.array([str(r.get("suite", "")) for r in val])
    names = [f"layers.{l}.{t}" for l in range(len(model.model.layers)) for t in ORDER]
    def mod(n):
        m = model.model
        for p in n.split("."): m = getattr(m, p)
        return m
    W0 = {n: mod(n).weight.detach().clone() for n in names}
    def set_base():
        for n in names: mod(n).weight.copy_(W0[n])
    done = set()
    if os.path.exists(f"{OUT}/results.jsonl"): done = {json.loads(l)["key"] for l in open(f"{OUT}/results.jsonl")}
    fout = open(f"{OUT}/results.jsonl", "a")
    def score(key, extra=None):
        """Score the model as its weights are now and append one line to results.jsonl."""
        ok, pred = run(); nll = tf_nll(val_tf).cpu().numpy().astype(np.float64)
        r = {"key": key, "acc": float(ok.mean()), "nll": float(nll.mean()),
             "bits": np.packbits(ok).tobytes().hex(), "negbits": np.packbits([p is not None and p < 0 for p in pred]).tobytes().hex(),
             "acc_g": {g: float(ok[val_grp == g].mean()) for g in GROUPS if (val_grp == g).any()},
             "nll_g": {g: float(nll[val_grp == g].mean()) for g in GROUPS if (val_grp == g).any()},
             "acc_l": {l: float(ok[val_lvl == l].mean()) for l in sorted(set(val_lvl)) if l},
             "acc_s": {l: float(ok[val_suite == l].mean()) for l in sorted(set(val_suite)) if l}, "n": len(val)}
        if extra: r.update(extra)
        fout.write(json.dumps(r) + "\n"); fout.flush(); done.add(key)
        log(f"{key:44s} acc {ok.mean():.4f} | " + " ".join(f"{g} {r['acc_g'].get(g, float('nan')):.3f}" for g in GROUPS) + f" | nll {nll.mean():.3f}")
else:
    names = None; done = set()
TYPE = lambda n: n.split(".")[-1].replace("_proj", ""); LAYER = lambda n: int(n.split(".")[1])

# ------------------------------------------------------------------ build: the mean updates, as two halves
def adapter_path(s, k):
    if s == 50: return f"{ROOT}/many190/lora_{k:02d}" if k < 190 else f"{ROOT}/steps50_extra/lora_{k:02d}"
    return f"{ROOT}/steps{s:02d}/lora_{k:02d}"
def build():
    f = f"{OUT}/energy.json"; energy = json.load(open(f)) if os.path.exists(f) else {}
    for s in STEPS:
        N = NLORA[s]
        if os.path.exists(f"{CACHE}/half_s{s}_1.pt") and energy.get(str(s), {}).get("N") == N: continue
        cfg = json.load(open(f"{adapter_path(s, 0)}/adapter_config.json")); scale = cfg["lora_alpha"] / cfg["r"]
        ads = [load_file(f"{adapter_path(s, k)}/adapter_model.safetensors") for k in range(N)]
        pre = "base_model.model.model."
        nm = names or sorted(k[len(pre):-len(".lora_A.weight")] for k in ads[0] if k.endswith(".lora_A.weight"))
        hs = [list(range(0, N, 2)), list(range(1, N, 2))]; half = [{}, {}]
        e = torch.zeros(N, dtype=torch.float64, device=DEV); pr = torch.zeros(N, dtype=torch.float64, device=DEV)
        for n in nm:
            A = torch.stack([ad[f"{pre}{n}.lora_A.weight"] for ad in ads]).to(DEV).float()      # [N, r, in]
            B = torch.stack([ad[f"{pre}{n}.lora_B.weight"] for ad in ads]).to(DEV).float()      # [N, out, r]
            hm = [scale / len(h) * (B[h].permute(1, 0, 2).reshape(B.shape[1], -1) @ A[h].reshape(-1, A.shape[2])) for h in hs]
            for q in range(2): half[q][n] = hm[q].cpu()
            full = (len(hs[0]) * hm[0] + len(hs[1]) * hm[1]) / N
            e += scale ** 2 * (torch.einsum("nor,nos->nrs", B, B).double() * torch.einsum("nri,nsi->nrs", A, A).double()).sum((1, 2))
            pr += scale * (torch.einsum("oi,nri->nor", full, A) * B).double().sum((1, 2))        # <dW_k, mean of all>
        torch.save(half[0], f"{CACHE}/half_s{s}_0.pt"); torch.save(half[1], f"{CACHE}/half_s{s}_1.pt")
        torch.save([{n: (ads[k][f"{pre}{n}.lora_A.weight"], ads[k][f"{pre}{n}.lora_B.weight"]) for n in nm} for k in range(min(SINGLES, N))],
                   f"{CACHE}/single_s{s}.pt")
        energy[str(s)] = {"N": N, "scale": scale, "e": e.tolist(), "proj": pr.tolist()}
        json.dump(energy, open(f, "w"))
        del ads, half; log(f"steps {s}: halves of the mean update of {N} LoRAs built | mean |dW|^2 {e.mean().item():.4g}")

H = {}
def load_h():
    global names
    for s in STEPS:
        if s not in H: H[s] = [torch.load(f"{CACHE}/half_s{s}_{q}.pt") for q in range(2)]
    if names is None: names = list(H[STEPS[0]][0].keys())
def X(s, n):
    """[3, out, in] float64: mean over even seeds, mean over odd seeds, mean over all seeds."""
    e, o = H[s][0][n].to(DEV).double(), H[s][1][n].to(DEV).double(); n0, n1 = (NLORA[s] + 1) // 2, NLORA[s] // 2
    return torch.stack([e, o, (n0 * e + n1 * o) / (n0 + n1)])
def xdot(P, Q):
    """Noise-corrected inner product of two such stacks: <even of one, odd of the other>, both ways, averaged."""
    return (0.5 * ((P[0] * Q[1]).sum() + (P[1] * Q[0]).sum())).item()

def left_modes(M, k):
    """Top-k left singular vectors of M [out, in], strongest first, through the smaller Gram matrix."""
    o, i = M.shape
    if o <= i:
        w, V = torch.linalg.eigh(M @ M.T); return V[:, -k:].flip(1).contiguous()
    w, V = torch.linalg.eigh(M.T @ M); V = V[:, -k:].flip(1); w = w[-k:].flip(0)
    return (M @ V) / w.clamp_min(1e-300).sqrt()
UC = {}
def modes(s, n):
    """Top-K output modes of the full mean at step count s (cached, so that stats and apply use the very same vectors)."""
    if (s, n) not in UC: UC[(s, n)] = left_modes(X(s, n)[2], K).cpu()
    return UC[(s, n)].to(DEV)

# ------------------------------------------------------------------ stats
def st_stats():
    L = len(STEPS); pairs = [(a, b) for a in range(L) for b in range(a, L)]
    C = np.zeros((len(names), L, K + 1, len(pairs))); msq = np.zeros((len(names), L))
    for ni, n in enumerate(names):
        Xs = [X(s, n) for s in STEPS]
        tot = [xdot(Xs[a], Xs[b]) for a, b in pairs]
        msq[ni] = [(x[2] ** 2).sum().item() for x in Xs]
        for b in range(L):
            if os.environ.get("GP_FAST"): C[ni, b, K] = tot; continue                  # totals only (modes left at zero)
            U = modes(STEPS[b], n)
            Q = [torch.einsum("ok,voi->vki", U, x[:2]) for x in Xs]                      # [2, K, in]
            for pi, (a, c) in enumerate(pairs):
                C[ni, b, :K, pi] = (0.5 * ((Q[a][0] * Q[c][1]).sum(1) + (Q[a][1] * Q[c][0]).sum(1))).cpu().numpy()
            C[ni, b, K] = tot
        if ni % 24 == 0: log(f"stats: module {ni} of {len(names)}")
    r6 = lambda a: [float(f"{x:.7g}") for x in a]
    json.dump({"steps": STEPS, "names": names, "K": K, "pairs": pairs, "nlora": {str(s): NLORA[s] for s in STEPS},
               "note": "C[module][basis step][mode 0..K-1, then total][pair] = noise-corrected <G_a, G_b> inside that output mode of the basis G",
               "C": [[[r6(C[ni, b, i]) for i in range(K + 1)] for b in range(L)] for ni in range(len(names))],
               "mean_sq": [r6(m) for m in msq]}, open(f"{OUT}/modestats_{TAG}.json", "w"))
    log(f"modestats_{TAG}.json written")
    T = C[:, 0, K].sum(0); P = {p: i for i, p in enumerate(pairs)}
    for a in range(L):
        log(f"steps {STEPS[a]}: |g|^2 {T[P[(a, a)]]:.5g} | |mean|^2 {msq[:, a].sum():.5g} | cosine(mean, G) {np.sqrt(T[P[(a, a)]] / msq[:, a].sum()):.4f}  "
            + "  ".join(f"cos(G{STEPS[a]},G{STEPS[b]}) {T[P[(a, b)]] / np.sqrt(T[P[(a, a)]] * T[P[(b, b)]]):.4f}" for b in range(a + 1, L)))

# ------------------------------------------------------------------ predictors
def keyfn(by):
    return {"global": lambda n: "all", "type": TYPE, "layer": lambda n: str(LAYER(n)), "module": lambda n: n}[by]
def predict(spec, n, Xs):
    """The prediction for module n as a [3, out, in] stack (from even halves, odd halves, full means)."""
    c = torch.tensor(spec["coef"][keyfn(spec["by"])(n)], dtype=torch.float64, device=DEV)       # [k + 1, p]: modes, then the rest
    k, p = c.shape[0] - 1, c.shape[1]
    Y = [Xs[s] for s in spec["inputs"]]
    for r in range(spec["rollouts"]):
        new = sum(c[k, j] * Y[-1 - j] for j in range(p))
        if k:
            U = (modes(spec["inputs"][-1], n) if r == 0 else left_modes(Y[-1][2], k))[:, :k]
            for j in range(p):
                new = new + torch.einsum("ok,vki->voi", U, (c[:k, j] - c[k, j])[None, :, None] * torch.einsum("ok,voi->vki", U, Y[-1 - j]))
        Y.append(new)
    if spec.get("rank"):                                      # keep only the top input-side directions of the full prediction
        V = left_modes(Y[-1][2].T, spec["rank"]); return torch.einsum("voi,ir,jr->voj", Y[-1], V, V)
    return Y[-1]

def st_apply(specfile):
    specs = json.load(open(specfile)); f = f"{OUT}/pstats_{TAG}.json"
    pst = json.load(open(f)) if os.path.exists(f) else {}
    only = [x for x in os.environ.get("GP_ONLY", "").split(",") if x]
    for spec in specs:
        key = spec["name"]
        if any(s not in STEPS for s in spec["inputs"]) or (only and not any(key.startswith(x) for x in only)): continue
        need = (not MOCK) and spec.get("eval", True) and key not in done
        if key in pst and not need and not spec.get("save"): continue
        t = time.time(); pp, raw, pg = [], [], {s: [] for s in STEPS}; sv = {}; rms = {}
        for n in names:
            Xs = {s: X(s, n) for s in STEPS}
            P = predict(spec, n, Xs)
            if spec.get("lam"):                                # noise control: add lam x (even - odd) / 2 of the newest input to the full version
                d = Xs[spec["inputs"][-1]]; P = torch.stack([P[0], P[1], P[2] + spec["lam"] * (d[0] - d[1]) / 2])
            pp.append(xdot(P, P)); raw.append((P[2] ** 2).sum().item())
            for s in STEPS: pg[s].append(xdot(P, Xs[s]))
            if need: mod(n).weight.copy_(W0[n] + P[2].float())
            if spec.get("save"):
                rms[n] = P[2].pow(2).mean().sqrt().item(); sv[n] = (P[2] / rms[n]).half().cpu()
        pst[key] = {"pp": pp, "raw": raw, "pg": {str(s): v for s, v in pg.items()},
                    **{x: spec[x] for x in ("inputs", "rollouts", "by", "target", "persist", "fold", "cfg") if x in spec}}
        json.dump(pst, open(f, "w"))
        if spec.get("save"):
            save_file(sv, f"{OUT}/{spec['save']}.safetensors"); json.dump({"rms": rms, "spec": spec["name"]}, open(f"{OUT}/{spec['save']}_scales.json", "w"))
        if need: score(key, {x: spec[x] for x in ("inputs", "rollouts", "target", "fold", "cfg") if x in spec})
        else: log(f"{key:44s} measured ({time.time() - t:.0f} s)")
    if not MOCK: set_base()

# ------------------------------------------------------------------ base: the measured G's
def st_base():
    if "base" not in done: set_base(); score("base")
    for s in STEPS:
        if f"G{s}" not in done:
            for n in names: mod(n).weight.copy_(W0[n] + X(s, n)[2].float())
            score(f"G{s}", {"steps": s})
    s = STEPS[-1]
    for q in range(2):
        if f"G{s}|half{q}" not in done:
            for n in names: mod(n).weight.copy_(W0[n] + H[s][q][n].cuda())
            score(f"G{s}|half{q}", {"steps": s})
    f = f"{CACHE}/single_s{s}.pt"
    if os.path.exists(f) and os.path.exists(f"{OUT}/energy.json") and f"G{s}|lora{SINGLES - 1}" not in done:
        sg = torch.load(f); sc = json.load(open(f"{OUT}/energy.json"))[str(s)]["scale"]
        for k in range(len(sg)):
            if f"G{s}|lora{k}" in done: continue
            for n in names: mod(n).weight.copy_(W0[n] + sc * (sg[k][n][1].cuda().float() @ sg[k][n][0].cuda().float()))
            score(f"G{s}|lora{k}", {"steps": s})
    set_base()

def st_save(s):
    d, rms = {}, {}
    for n in names:
        g = X(s, n)[2]; rms[n] = g.pow(2).mean().sqrt().item(); d[n] = (g / rms[n]).half().cpu()
    save_file(d, f"{OUT}/G_steps{s:02d}.safetensors")
    json.dump({"note": "tensor * rms = g = mean_i (alpha/r) B_i A_i", "rms": rms, "N": NLORA[s]}, open(f"{OUT}/G_scales_{s}.json", "w"))
    log(f"G_steps{s:02d}.safetensors written")

i = 0
while i < len(STAGES):
    st = STAGES[i]; i += 1; log(f"=== {st}")
    if st == "build": build(); continue
    load_h()
    if st == "base": st_base()
    elif st == "stats": st_stats()
    elif st == "apply": st_apply(STAGES[i]); i += 1
    elif st == "save": st_save(int(STAGES[i])); i += 1
    upload()
log("ALL DONE")
