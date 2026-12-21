"""Stamp out N LoRAs on the same 6.4k examples, then build their Gram matrix.

Each LoRA: same recipe as run 1 (LoRA r16/a32, dropout 0, all linear layers, bs128, lr 2e-4 cosine with 3% warmup,
AdamW, no system prompt, answer-only logits, split tokenization for negatives), 50 steps = 6,400 examples.
The examples are the first 6,400 of run 1's shuffled training set (seed 42), the same for every LoRA.
LoRA k uses seed k for BOTH its init (lora_A) and the order of the 6,400 examples (as experiment_1's factory_train.py).

Then K[i, j] = <dW_i, dW_j> summed over all modules, with dW = (alpha/r) B A, as in
many_loras/further-experiments/hf_groups/gram.py. Also K per module type and per layer.

Writes OUT/lora_XX/ (adapters), OUT/val.jsonl (val accuracy of each LoRA), OUT/gram.npz, OUT/log.txt.
Usage: python train_many.py OUT N [STEPS]
STEPS (default 50 = the 190 LoRAs) only changes how many steps are taken: LoRA k still uses seed k for its init and for
the order of the same 6,400 examples, so a 25-step LoRA sees exactly the first 25 batches its 50-step twin saw. The
cosine schedule spans STEPS steps (warmup is 1 step for every step count up to 66). The data folder can be set with ARITH_DATA.
With more than 50 steps the run carries on into fresh examples: the first 50 batches are the seed-k order of the same
6,400 examples (so the 50-step twin saw exactly those), batch 51 onwards is a seed-k order of the next STEPS * 128 - 6,400
examples of the same shuffled training set. Nothing is seen twice. At 200 steps the warmup is 6 steps.
To use the GPU fully, several copies can run side by side: SHARD=i/K trains only the seeds k with k % K == i that are at
least START (default 0), and writes its own log and val file (log_i.txt, val_i.jsonl); such a copy does not build the
Gram matrix. A final run without SHARD finds every adapter present, trains nothing and builds the Gram matrix.
"""
import os, sys, json, re, time, math, random
import numpy as np
import torch, torch.nn.functional as F
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model

DATA = os.environ.get("ARITH_DATA", "/content/arith_sft")
OUT = sys.argv[1] if len(sys.argv) > 1 else "/content/many"
NLORA = int(sys.argv[2]) if len(sys.argv) > 2 else 24
STEPS = int(sys.argv[3]) if len(sys.argv) > 3 else None
NEX, BS, LR, WARMUP, WD, CLIP, R, ALPHA = 6400, 128, 2e-4, 0.03, 0.01, 1.0, 16, 32
MID = "Qwen/Qwen2.5-0.5B-Instruct"
PREFILL = "The answer is "
L, VAL_N = 40, 500
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
SHARD = os.environ.get("SHARD"); START = int(os.environ.get("START", 0))
SI, SK = (int(x) for x in SHARD.split("/")) if SHARD else (0, 1)
SUF = f"_{SI}" if SHARD else ""
os.makedirs(OUT, exist_ok=True)
logf = open(f"{OUT}/log{SUF}.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()

dev = torch.cuda.get_device_name(0)
BF16 = torch.cuda.is_bf16_supported() and "T4" not in dev
DT = torch.bfloat16 if BF16 else torch.float16
tok = AutoTokenizer.from_pretrained(MID)
def prompt(q): return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
def load(name): return [json.loads(l) for l in open(f"{DATA}/{name}.jsonl")]

# ---- the 6,400 examples: run 1's shuffle (seed 42), first NEX ----
random.seed(42); train = load("train"); random.shuffle(train)   # identical to train_lora.py
NTOT = max(NEX, (STEPS or 0) * BS)                              # more than 50 steps: carry on into fresh examples
train = train[:NTOT]
P = tok([prompt(r["messages"][0]["content"]) for r in train], add_special_tokens=False)["input_ids"]
PP = tok([prompt(r["messages"][0]["content"]) + PREFILL for r in train], add_special_tokens=False)["input_ids"]
A_ = tok([f"{r['ans']}.<|im_end|>\n" for r in train], add_special_tokens=False)["input_ids"]
ids = torch.full((NTOT, L), tok.pad_token_id); lab = torch.full((NTOT, L), -100); att = torch.zeros((NTOT, L), dtype=torch.long)
for i in range(NTOT):
    assert PP[i][:len(P[i])] == P[i]
    s = PP[i] + A_[i]
    ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; lab[i, len(P[i]):len(s)] = torch.tensor(s[len(P[i]):])
ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
val = load("val")[:VAL_N]
log(f"GPU {dev} | {DT} | {NLORA} LoRAs x {STEPS or NEX // BS} steps of {BS} from {NTOT} examples | out {OUT}")

def parse(s):
    m = re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",", "")) if m else None

@torch.no_grad()
def val_acc(model, inner):
    model.eval(); inner.config.use_cache = True; tok.padding_side = "left"; ok = 0
    for i in range(0, len(val), 250):
        chunk = val[i:i + 250]
        enc = tok([prompt(r["messages"][0]["content"]) + PREFILL for r in chunk], return_tensors="pt", padding=True,
                  add_special_tokens=False).to("cuda")
        with torch.autocast("cuda", dtype=DT):
            g = model.generate(**enc, max_new_tokens=10, do_sample=False, pad_token_id=tok.pad_token_id)
        ok += sum(parse(tok.decode(s[enc.input_ids.shape[1]:], skip_special_tokens=True)) == r["ans"] for r, s in zip(chunk, g))
    return ok / len(val)

# ---- train N LoRAs ----
steps = STEPS or NEX // BS; warm = max(1, int(WARMUP * steps))
valf = open(f"{OUT}/val{SUF}.jsonl", "a")
T0 = time.time()
for k in range(START, NLORA):
    if k % SK != SI: continue
    if os.path.exists(f"{OUT}/lora_{k:02d}/adapter_model.safetensors"):
        continue
    t = time.time()
    torch.manual_seed(k)                                   # init of lora_A
    base = AutoModelForCausalLM.from_pretrained(MID, dtype=DT).cuda(); base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=R, lora_alpha=ALPHA, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=TARGETS))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    inner = model.base_model.model; model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD, fused=True)
    scaler = torch.amp.GradScaler("cuda", enabled=not BF16)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
            else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))
    gen = torch.Generator().manual_seed(k)
    order = torch.randperm(NEX, generator=gen)                                        # data order
    if NTOT > NEX: order = torch.cat([order, NEX + torch.randperm(NTOT - NEX, generator=gen)])
    order = order.cuda()
    losses = []
    for step in range(steps):
        b = order[step * BS:(step + 1) * BS]
        x, y, a = ids[b], lab[b], att[b]
        n = int(a.sum(1).max()); x, y, a = x[:, :n], y[:, :n], a[:, :n]
        with torch.autocast("cuda", dtype=DT):
            h = inner.model(input_ids=x, attention_mask=a).last_hidden_state
            tgt = y[:, 1:]; mask = tgt != -100
            logits = inner.lm_head(h[:, :-1][mask])
        loss = F.cross_entropy(logits.float(), tgt[mask])
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, CLIP)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        losses.append(loss.item())
    acc = val_acc(model, inner)
    model.save_pretrained(f"{OUT}/lora_{k:02d}")
    valf.write(json.dumps({"lora": k, "val_acc": acc, "loss_last10": float(np.mean(losses[-10:])), "sec": time.time() - t}) + "\n"); valf.flush()
    log(f"lora {k:02d}: val {acc:.3f} | loss(last 10) {np.mean(losses[-10:]):.4f} | {time.time() - t:.0f}s | total {(time.time() - T0) / 60:.1f} min")
    del model, inner, base, opt, params; torch.cuda.empty_cache()

if SHARD: log("SHARD DONE"); sys.exit(0)
# ---- Gram matrix K[i,j] = <dW_i, dW_j>, dW = (alpha/r) B A ----
log("building Gram matrix")
ads = [load_file(f"{OUT}/lora_{k:02d}/adapter_model.safetensors", device="cpu") for k in range(NLORA)]
cfg = json.load(open(f"{OUT}/lora_00/adapter_config.json"))
scale = cfg["lora_alpha"] / cfg["r"]
rx = re.compile(r"(.*)\.lora_A\.weight$")
mods = sorted(m.group(1) for k in ads[0] if (m := rx.match(k)))
K = np.zeros((NLORA, NLORA)); Kt, Kl = {}, {}
for mod in mods:
    A = torch.stack([ad[f"{mod}.lora_A.weight"] for ad in ads]).cuda().double()          # [N, r, in]
    B = torch.stack([ad[f"{mod}.lora_B.weight"] for ad in ads]).cuda().double() * scale  # [N, out, r]
    km = ((torch.einsum("ird,jsd->ijrs", A, A) * torch.einsum("ior,jos->ijrs", B, B)).sum((2, 3))).cpu().numpy()
    K += km
    typ = mod.split(".")[-1]; lay = int(re.search(r"layers\.(\d+)\.", mod).group(1))
    Kt[typ] = Kt.get(typ, 0) + km; Kl[lay] = Kl.get(lay, 0) + km
np.savez(f"{OUT}/gram.npz", K=K, **{f"type_{t}": v for t, v in Kt.items()}, **{f"layer_{l:02d}": v for l, v in Kl.items()})
E = np.diag(K).mean(); S = (K.sum() - np.trace(K)) / (NLORA * (NLORA - 1))
rho = (E - S) / S
log(f"{len(mods)} modules | {NLORA} LoRAs | E {E:.4g} | S {S:.4g} | rho {rho:.3f} | cosine(mean of {NLORA}, G) {1 / math.sqrt(1 + rho / NLORA):.4f}"
    f" | LoRAs for cosine 0.9: {rho * 0.81 / 0.19:.1f}")
json.dump({"N": NLORA, "E": float(E), "S": float(S), "rho": float(rho), "cos_mean": 1 / math.sqrt(1 + rho / NLORA), "n_for_0.9": rho * 0.81 / 0.19},
          open(f"{OUT}/rho.json", "w"))
log("ALL DONE")
