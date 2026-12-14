"""Build the mean update of N LoRAs, test it, and describe it.

1. mean dW per module = (alpha/r)/N * sum_i B_i A_i   (also the means of the even and odd seeds, for the spectrum)
2. test: merge W + c * mean dW into the base model (fp32, TF32 off: the update is ~0.1% of W, bf16 would round it away),
   eval with the baseline protocol. Scales c, ablations (attention only, MLP only, layer bands), and comparisons:
   one LoRA, the mean of 24, the mean of all N. A sanity check first: one LoRA merged must match its PEFT val score.
3. describe: shared spectrum per module from the two halves: C = sym(X_even^T X_odd) has expectation M^T M (the noise
   cross terms have mean 0), so its eigenvalues estimate the squared singular values of the shared update M.
   Also the top output directions of the mean update in the last layers, read through the unembedding.

Usage: python build_mean.py /content/many 190      -> /content/many/mean/{log.txt, results.json}
"""
import os, sys, json, re, time
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM

D = sys.argv[1]; N = int(sys.argv[2])
OUT = f"{D}/mean"; os.makedirs(OUT, exist_ok=True)
MID = "Qwen/Qwen2.5-0.5B-Instruct"; PREFILL = "The answer is "
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
T0 = time.time()

# ---------------------------------------------------------------- load adapters, build means
cfg = json.load(open(f"{D}/lora_00/adapter_config.json")); scale = cfg["lora_alpha"] / cfg["r"]
ads = [load_file(f"{D}/lora_{k:02d}/adapter_model.safetensors") for k in range(N)]
rx = re.compile(r"base_model\.model\.(.*)\.lora_A\.weight$")
mods = sorted(m.group(1) for k in ads[0] if (m := rx.match(k)))
def delta(idx, mod):
    A = torch.cat([ads[i][f"base_model.model.{mod}.lora_A.weight"] for i in idx]).cuda()       # [n r, in]
    B = torch.cat([ads[i][f"base_model.model.{mod}.lora_B.weight"] for i in idx], 1).cuda()    # [out, n r]
    return (B @ A) * (scale / len(idx))
allidx, even, odd = list(range(N)), list(range(0, N, 2)), list(range(1, N, 2))
mean, spec, stats = {}, {}, {}
for mod in mods:
    X = delta(allidx, mod); Xe = delta(even, mod); Xo = delta(odd, mod)
    mean[mod] = X
    # shared spectrum on the smaller side
    if X.shape[1] <= X.shape[0]:
        C = (Xe.T.double() @ Xo.double()); C = (C + C.T) / 2
    else:
        C = (Xe.double() @ Xo.T.double()); C = (C + C.T) / 2
    ev = torch.linalg.eigvalsh(C).flip(0).cpu().numpy()            # estimates of sigma_k(M)^2, descending
    pos = ev[ev > 0]; tot = pos.sum()
    cum = np.cumsum(pos) / tot
    sv = torch.linalg.svdvals(X.double()).cpu().numpy()
    stats[mod] = {"mean_sq": float((X.double() ** 2).sum()), "shared_sq_est": float(ev.sum()),
                  "k50": int(np.searchsorted(cum, 0.5) + 1), "k90": int(np.searchsorted(cum, 0.9) + 1),
                  "top1_share": float(pos[0] / tot), "top16_share": float(cum[min(15, len(cum) - 1)]),
                  "mean_sv_top5": [float(v) for v in sv[:5]], "neg_mass": float(-ev[ev < 0].sum() / tot)}
    del Xe, Xo, C
log(f"built means for {len(mods)} modules in {time.time() - T0:.0f}s")

# ---------------------------------------------------------------- model + eval
tok = AutoTokenizer.from_pretrained(MID); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).cuda().eval()
W0 = {m: model.get_submodule(m).weight.data.clone() for m in mods}
def set_delta(d, c=1.0, keep=lambda m: True):
    for m in mods:
        w = model.get_submodule(m).weight.data
        w.copy_(W0[m])
        if d is not None and keep(m):
            w.add_(d[m], alpha=c)
def prompt(q): return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{PREFILL}"
def parse(s):
    m = re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",", "")) if m else None
def load(name): return [json.loads(l) for l in open(f"/content/arith_sft/{name}.jsonl")]
val, test, ood = load("val")[:500], load("test"), load("test_ood")
@torch.no_grad()
def evaluate(rows, bs=250):
    ok, lv = 0, {}
    for i in range(0, len(rows), bs):
        ch = rows[i:i + bs]
        enc = tok([prompt(r["messages"][0]["content"]) for r in ch], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        g = model.generate(**enc, max_new_tokens=10, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, s in zip(ch, g):
            good = parse(tok.decode(s[enc.input_ids.shape[1]:], skip_special_tokens=True)) == r["ans"]
            ok += good; lv.setdefault(r["level"], []).append(good)
    return ok / len(rows), {k: sum(v) / len(v) for k, v in lv.items()}

R = {"stats": stats}
# sanity: one LoRA merged in fp32 vs its PEFT val score
one = {m: delta([0], m) for m in mods}
set_delta(one); a, _ = evaluate(val)
peft0 = json.loads(open(f"{D}/val.jsonl").readline())["val_acc"]
log(f"sanity: lora_00 merged fp32 val {a:.3f} vs PEFT {peft0:.3f}"); R["sanity"] = {"merged": a, "peft": peft0}
set_delta(None); base_val, _ = evaluate(val); log(f"base val {base_val:.3f}"); R["base_val"] = base_val

# scales
R["scales"] = {}
for c in (0.5, 1, 1.5, 2, 3, 4, 6):
    set_delta(mean, c); a, _ = evaluate(val); R["scales"][c] = a; log(f"mean x{c}: val {a:.3f}")
best_c = max(R["scales"], key=R["scales"].get)

# ablations at c = 1 and at best c
layer = lambda m: int(re.search(r"layers\.(\d+)\.", m).group(1))
abl = {"attention only": lambda m: "self_attn" in m, "MLP only": lambda m: "mlp" in m,
       "layers 0-7 only": lambda m: layer(m) < 8, "layers 8-15 only": lambda m: 8 <= layer(m) < 16,
       "layers 16-23 only": lambda m: layer(m) >= 16, "without layers 0-7": lambda m: layer(m) >= 8,
       "without layers 8-15": lambda m: not 8 <= layer(m) < 16, "without layers 16-23": lambda m: layer(m) < 16}
for t in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
    abl[f"without {t}"] = (lambda t: lambda m: not m.endswith(t))(t)
R["ablations"] = {}
for c in sorted({1, best_c}):
    for name, keep in abl.items():
        set_delta(mean, c, keep); a, _ = evaluate(val); R["ablations"][f"x{c} {name}"] = a; log(f"x{c} {name}: val {a:.3f}")

# test + ood: base, one LoRA, mean of 24, mean of N at c=1 and best c
mean24 = {m: delta(list(range(24)), m) for m in mods}
R["test"] = {}
for name, d, c in [("base", None, 1), ("one LoRA (seed 0)", one, 1), ("mean of 24", mean24, 1),
                   (f"mean of {N}", mean, 1), (f"mean of {N} x{best_c}", mean, best_c)]:
    set_delta(d, c); ta, tl = evaluate(test); oa, ol = evaluate(ood)
    R["test"][name] = {"test": ta, "ood": oa, "levels": tl, "ood_levels": ol}
    log(f"{name:<22} test {ta:.3f}  ood {oa:.3f}")
del mean24

# ---------------------------------------------------------------- what the main update writes: top output directions
emb = model.model.embed_tokens.weight.data                         # tied unembedding [V, 896]
normw = model.model.norm.weight.data
R["directions"] = {}
for L in (20, 21, 22, 23):
    for t in ("mlp.down_proj", "self_attn.o_proj"):
        m = f"model.layers.{L}.{t}"
        U, Sv, Vh = torch.linalg.svd(mean[m].double(), full_matrices=False)
        out = []
        for k in range(3):
            u = U[:, k].float()
            # sign: orient so the direction is what the update adds on average (sign of the singular pair is arbitrary)
            logits = emb @ (normw * u)
            top = torch.topk(logits, 12).indices.tolist(); bot = torch.topk(-logits, 12).indices.tolist()
            out.append({"sv": float(Sv[k]), "plus": [tok.decode([i]) for i in top], "minus": [tok.decode([i]) for i in bot]})
        R["directions"][m] = out
        log(f"{m} top-1 direction: + {out[0]['plus'][:8]} | - {out[0]['minus'][:8]}")

json.dump(R, open(f"{OUT}/results.json", "w"), indent=1)
log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")
