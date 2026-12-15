"""Arithmetic accuracy of the shared update G at each step count, added to the base weights as a full-rank update.

For a set of LoRAs trained for s steps, the shared update is estimated by the plain mean of their updates
    g_s = mean_i (alpha / r) B_i A_i                      (one dense [out, in] matrix per module, no random A left in it)
and the model  W + c * g_s  is scored. c = 1 is the shared part exactly as every LoRA carries it. In the window picture
(B_i = G A_i^T) the same matrix is G * r / (3 in), so c = 3 in / r ("G scale", 168 for the 896-wide inputs) would undo the
shrinkage that reading through a rank-16 window causes; a sweep over c shows which scale the model can actually use.

Eval setup (the one of always_on/gpu_causal.py, "Experiment 1"): all 2,000 validation questions, fp32 weights, no system
prompt, prefill "The answer is ", plain greedy argmax for 10 new tokens, first integer in the output is the answer.

Also written, for later comparisons between the G's:
  stats.json : per module, inner products between the g's of every pair of step counts. They are taken between the mean
               over even seeds of one and the mean over odd seeds of the other, so the noise left in each mean (and the
               noise shared by LoRAs with the same seed) does not inflate them; <even, odd> at one step count is |g|^2.
  G_stepsXX.safetensors : g_s per module as float16 after dividing by its RMS; the RMS values are in G_scales.json.

Usage: python eval_g.py OUT STEPS:DIR:N [STEPS:DIR:N ...]        e.g.  eval_g.py /content/eval 50:/content/hfdl/many190:190
"""
import os, sys, json, re, time
import numpy as np, torch
from safetensors.torch import load_file, save_file
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers; transformers.logging.set_verbosity_error()

OUT = sys.argv[1]; SETS = [(int(a), b, int(c)) for a, b, c in (x.split(":") for x in sys.argv[2:])]
DATA = os.environ.get("ARITH_DATA", "/content/arith_sft")
MID = "Qwen/Qwen2.5-0.5B-Instruct"
CS = [0.25, 0.5, 0.71, 1.0, 1.41, 2.0, 2.83, 4.0, 5.66, 8.0, 16.0, 32.0, 64.0, 128.0]
SINGLES = 8
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
T0 = time.time()
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()

tok = AutoTokenizer.from_pretrained(MID)
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).cuda().eval()
val = [json.loads(l) for l in open(f"{DATA}/val.jsonl")]
T = lambda s: tok(s, add_special_tokens=False)["input_ids"]
ex = [T(f"<|im_start|>user\n{r['messages'][0]['content']}<|im_end|>\n<|im_start|>assistant\nThe answer is ") for r in val]
BS = 1000; batches = []
for i in range(0, len(ex), BS):                          # left padded, built once
    ch = ex[i:i + BS]; n = max(len(e) for e in ch)
    ids = torch.full((len(ch), n), tok.pad_token_id); att = torch.zeros((len(ch), n), dtype=torch.long)
    for b, e in enumerate(ch): ids[b, n - len(e):] = torch.tensor(e); att[b, n - len(e):] = 1
    batches.append((ids.cuda(), att.cuda()))
def parse(s):
    m = re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",", "")) if m else None
def run():
    ok = []; i = 0
    for ids, att in batches:
        B = ids.shape[0]
        out = model.model(input_ids=ids, attention_mask=att, use_cache=True); past = out.past_key_values
        nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1); gen = [nxt]; a = att
        for _ in range(9):
            a = torch.cat([a, torch.ones((B, 1), dtype=torch.long, device="cuda")], 1)
            out = model.model(input_ids=nxt[:, None], attention_mask=a, past_key_values=past, use_cache=True); past = out.past_key_values
            nxt = model.lm_head(out.last_hidden_state[:, -1]).argmax(-1); gen.append(nxt)
        g = torch.stack(gen, 1).cpu()
        ok += [parse(tok.decode(g[b], skip_special_tokens=True)) == val[i + b]["ans"] for b in range(B)]; i += B
    return np.array(ok)

ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
names = [f"layers.{l}.{t}" for l in range(len(model.model.layers)) for t in ORDER]
def mod(n):
    m = model.model
    for p in n.split("."): m = getattr(m, p)
    return m
W0 = {n: mod(n).weight.detach().clone() for n in names}
def set_weights(delta=None, c=1.0):
    """W = W0 + c * delta; c may be a dict of per-module multipliers; delta None restores the base model."""
    for n in names:
        if delta is None: mod(n).weight.copy_(W0[n])
        else: mod(n).weight.copy_(W0[n] + (c[n] if isinstance(c, dict) else c) * delta[n].cuda())

fout = open(f"{OUT}/results.jsonl", "a")
def rec(key, extra=None):
    ok = run(); r = {"key": key, "acc": float(ok.mean()), "bits": np.packbits(ok).tobytes().hex()}
    if extra: r.update(extra)
    fout.write(json.dumps(r) + "\n"); fout.flush(); log(f"{key:34s} {ok.mean():.4f}")
    return ok.mean()

rec("base")

# ---- the mean update of each set, kept as two halves (even seeds, odd seeds) on the CPU ----
half, single, NH, meta = {}, {}, {}, {"sets": {}, "names": names, "cs": CS}
for s, D, N in SETS:
    cfg = json.load(open(f"{D}/lora_00/adapter_config.json")); scale = cfg["lora_alpha"] / cfg["r"]; R = cfg["r"]
    ads = [load_file(f"{D}/lora_{k:02d}/adapter_model.safetensors") for k in range(N)]
    hs = [list(range(0, N, 2)), list(range(1, N, 2))]; NH[s] = [len(h) for h in hs]
    half[s] = [{}, {}]; single[s] = [{} for _ in range(SINGLES)]
    for n in names:
        A = torch.stack([ad[f"base_model.model.model.{n}.lora_A.weight"] for ad in ads]).cuda().float()      # [N, r, in]
        B = torch.stack([ad[f"base_model.model.model.{n}.lora_B.weight"] for ad in ads]).cuda().float()      # [N, out, r]
        for q, h in enumerate(hs):
            half[s][q][n] = (scale / len(h) * (B[h].permute(1, 0, 2).reshape(B.shape[1], -1) @ A[h].reshape(-1, A.shape[2]))).cpu()
        for k in range(SINGLES): single[s][k][n] = (A[k].cpu(), B[k].cpu())
    meta["sets"][str(s)] = {"dir": D, "N": N, "scale": scale, "r": R}
    del ads; log(f"steps {s}: mean update of {N} LoRAs built")
full = lambda s, n: (NH[s][0] * half[s][0][n] + NH[s][1] * half[s][1][n]) / sum(NH[s])

# ---- inner products between the g's (float64 sums), per module ----
steps = [s for s, _, _ in SETS]; stats = {"steps": steps, "names": names, "gg": {}, "mean_sq": {}}
for s in steps:
    stats["mean_sq"][str(s)] = [(full(s, n).cuda().double() ** 2).sum().item() for n in names]       # |mean of N|^2, noise included
for i, s in enumerate(steps):
    for t in steps[i:]:
        v = []
        for n in names:
            e1, o1, e2, o2 = (x[n].cuda().double() for x in (half[s][0], half[s][1], half[t][0], half[t][1]))
            v.append((0.5 * ((e1 * o2).sum() + (o1 * e2).sum())).item())
        stats["gg"][f"{s},{t}"] = v
json.dump(stats, open(f"{OUT}/stats.json", "w"))
log("pairwise statistics written")
for s in steps:
    S = sum(stats["gg"][f"{s},{s}"]); M = sum(stats["mean_sq"][str(s)])
    log(f"steps {s}: |g|^2 {S:.5g} | |mean|^2 {M:.5g} | measured cosine(mean of {sum(NH[s])}, G) {np.sqrt(S / M):.4f}")
for i, s in enumerate(steps):
    for t in steps[i + 1:]:
        log(f"cosine(G at {s}, G at {t}) = {sum(stats['gg'][f'{s},{t}']) / np.sqrt(sum(stats['gg'][f'{s},{s}']) * sum(stats['gg'][f'{t},{t}'])):.4f}"
            f" | size ratio {np.sqrt(sum(stats['gg'][f'{s},{s}']) / sum(stats['gg'][f'{t},{t}'])):.3f}")

# ---- accuracy ----
for s in steps:
    g = {n: full(s, n).cuda() for n in names}
    for c in CS:
        set_weights(g, c); rec(f"s{s}|mean|c={c:g}", {"steps": s, "c": c})
    r = meta["sets"][str(s)]["r"]
    set_weights(g, {n: 3 * g[n].shape[1] / r for n in names}); rec(f"s{s}|mean|Gscale", {"steps": s, "c": "3in/r"})
    for q in range(2):
        set_weights(half[s][q], 1.0); rec(f"s{s}|half{q}|c=1", {"steps": s, "c": 1.0})
    sc = meta["sets"][str(s)]["scale"]
    for k in range(SINGLES):
        set_weights({n: sc * (single[s][k][n][1].cuda() @ single[s][k][n][0].cuda()) for n in names}, 1.0)
        rec(f"s{s}|lora{k}", {"steps": s, "c": 1.0})
    del g; torch.cuda.empty_cache()
set_weights(None); rec("base_again")

# ---- the g's themselves, for later work ----
scales = {}
for s in steps:
    d = {}; scales[str(s)] = {}
    for n in names:
        g = full(s, n); rms = g.pow(2).mean().sqrt().item(); scales[str(s)][n] = rms
        d[n] = (g / rms).half()
    save_file(d, f"{OUT}/G_steps{s:02d}.safetensors")
json.dump({"note": "tensor * rms = g = mean_i (alpha/r) B_i A_i; G in the window scale is g * 3 in / r", "rms": scales, "sets": meta["sets"]},
          open(f"{OUT}/G_scales.json", "w"))
json.dump(meta, open(f"{OUT}/meta.json", "w"))
log("ALL DONE")
