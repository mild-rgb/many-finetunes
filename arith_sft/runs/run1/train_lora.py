"""Run 1: LoRA fine-tune of Qwen2.5-0.5B-Instruct on arithmetic.

Settings follow config.yaml (LoRA r16/a32, dropout 0, all linear layers,
bs128, lr 2e-4 cosine, 3% warmup, 1 epoch, no system prompt, answer-only
logits, no torch.compile). bf16 on L4/A100, fp16 + GradScaler on T4.

Tokenization fix: prompt+prefill ("...assistant\\nThe answer is ") and the
answer ("{N}.<|im_end|>\\n") are tokenized separately, so negative answers
become 'Ġ','-',digits exactly as the eval prefill produces them.

Writes to OUT: log.txt, curve.jsonl (val accuracy every EVAL_EVERY steps),
best_adapter/, final_adapter/, test_results.json, summary.json.
"""
import os, sys, json, re, time, math, random
import torch, torch.nn.functional as F
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel

DATA = "/content/arith_sft"
OUT = sys.argv[1] if len(sys.argv) > 1 else "/content/run1"
EVAL_EVERY = 50
VAL_N = 1000
BS, EPOCHS, LR, WARMUP, WD, CLIP, SEED = 128, 1, 2e-4, 0.03, 0.01, 1.0, 42
MID = "Qwen/Qwen2.5-0.5B-Instruct"
PREFILL = "The answer is "
L = 40

os.makedirs(OUT, exist_ok=True)
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()

random.seed(SEED); torch.manual_seed(SEED)
dev = torch.cuda.get_device_name(0)
BF16 = torch.cuda.is_bf16_supported() and "T4" not in dev
DT = torch.bfloat16 if BF16 else torch.float16
log(f"GPU {dev} | dtype {DT} | out {OUT}")

tok = AutoTokenizer.from_pretrained(MID)
def prompt(q):
    return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
def load(name):
    return [json.loads(l) for l in open(f"{DATA}/{name}.jsonl")]

# ---- training tensors ----
train = load("train"); random.shuffle(train)
P = tok([prompt(r["messages"][0]["content"]) for r in train], add_special_tokens=False)["input_ids"]
PP = tok([prompt(r["messages"][0]["content"]) + PREFILL for r in train], add_special_tokens=False)["input_ids"]
A = tok([f"{r['ans']}.<|im_end|>\n" for r in train], add_special_tokens=False)["input_ids"]
for i in range(len(train)):
    assert PP[i][:len(P[i])] == P[i], "prompt/prefill tokenization not prefix-stable"
    assert train[i]["messages"][1]["content"] == f"{PREFILL}{train[i]['ans']}."
N = len(train)
ids = torch.full((N, L), tok.pad_token_id); lab = torch.full((N, L), -100); att = torch.zeros((N, L), dtype=torch.long)
for i in range(N):
    s = PP[i] + A[i]
    ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1
    lab[i, len(P[i]):len(s)] = torch.tensor(s[len(P[i]):])   # loss on prefill + answer
ids, lab, att = ids.cuda(), lab.cuda(), att.cuda()
neg = next(i for i in range(N) if train[i]["ans"] < 0)
log("negative example tokens:", tok.convert_ids_to_tokens(PP[neg][-4:] + A[neg]))
log(f"train {N} examples, max len {int(att.sum(1).max())}")

# ---- model ----
base = AutoModelForCausalLM.from_pretrained(MID, dtype=DT).cuda()
base.config.use_cache = False
model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
for p in model.parameters():
    if p.requires_grad: p.data = p.data.float()
inner = model.base_model.model
params = [p for p in model.parameters() if p.requires_grad]
log(f"trainable params {sum(p.numel() for p in params)/1e6:.1f}M")
opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD, fused=True)
scaler = torch.amp.GradScaler("cuda", enabled=not BF16)
steps = EPOCHS * (N // BS); warm = max(1, int(WARMUP * steps))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm
        else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm))))

# ---- eval (same protocol as the baseline) ----
def parse(s):
    m = re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",", "")) if m else None
@torch.no_grad()
def evaluate(rows, bs=250):
    model.eval(); inner.config.use_cache = True; tok.padding_side = "left"; out = []
    for i in range(0, len(rows), bs):
        chunk = rows[i:i + bs]
        enc = tok([prompt(r["messages"][0]["content"]) + PREFILL for r in chunk], return_tensors="pt",
                  padding=True, add_special_tokens=False).to("cuda")
        with torch.autocast("cuda", dtype=DT):
            g = model.generate(**enc, max_new_tokens=10, do_sample=False, pad_token_id=tok.pad_token_id)
        for r, seq in zip(chunk, g):
            text = tok.decode(seq[enc.input_ids.shape[1]:], skip_special_tokens=True); p = parse(text)
            out.append({"q": r["messages"][0]["content"], "level": r["level"], "op": r["op"], "ans": r["ans"],
                        "out": text, "pred": p, "ok": p == r["ans"]})
    model.train(); inner.config.use_cache = False
    return out
def summarize(res):
    by = defaultdict(list)
    for r in res: by[r["op"]].append(r["ok"])
    negs = [r["ok"] for r in res if r["op"] == "-" and r["ans"] < 0]
    return {"acc": sum(r["ok"] for r in res) / len(res), **{f"acc{k}": sum(v) / len(v) for k, v in by.items()},
            "acc_neg": sum(negs) / max(1, len(negs))}

val = load("val")[:VAL_N]
curve = open(f"{OUT}/curve.jsonl", "a")
def val_point(step, loss_avg):
    t = time.time(); s = summarize(evaluate(val))
    rec = {"step": step, "examples": step * BS, "train_loss": loss_avg, **{k: round(v, 4) for k, v in s.items()},
           "lr": sched.get_last_lr()[0], "elapsed_min": round((time.time() - T0) / 60, 2), "eval_s": round(time.time() - t, 1)}
    curve.write(json.dumps(rec) + "\n"); curve.flush()
    log(f"step {step:4d} ex {step*BS:6d} loss {loss_avg:.4f} | val {s['acc']:.3f} "
        f"(+ {s['acc+']:.2f} - {s['acc-']:.2f} * {s['acc*']:.2f} / {s['acc/']:.2f} neg {s['acc_neg']:.2f}) "
        f"| {rec['elapsed_min']} min")
    return s["acc"]

# ---- train ----
T0 = time.time(); best = -1; losses = []
best = max(best, val_point(0, float("nan")))
model.save_pretrained(f"{OUT}/best_adapter")
model.train()
for step in range(1, steps + 1):
    sl = slice((step - 1) * BS, step * BS)
    x, y, a = ids[sl], lab[sl], att[sl]
    n = int(a.sum(1).max()); x, y, a = x[:, :n], y[:, :n], a[:, :n]
    with torch.autocast("cuda", dtype=DT):
        h = inner.model(input_ids=x, attention_mask=a).last_hidden_state
        tgt = y[:, 1:]; mask = tgt != -100
        logits = inner.lm_head(h[:, :-1][mask])
    loss = F.cross_entropy(logits.float(), tgt[mask])
    scaler.scale(loss).backward(); scaler.unscale_(opt)
    torch.nn.utils.clip_grad_norm_(params, CLIP)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
    losses.append(loss.item())
    if step % EVAL_EVERY == 0 or step == steps:
        acc = val_point(step, sum(losses) / len(losses)); losses = []
        if acc > best:
            best = acc; model.save_pretrained(f"{OUT}/best_adapter"); log(f"  new best {best:.3f}, saved")
train_min = (time.time() - T0) / 60
model.save_pretrained(f"{OUT}/final_adapter")
log(f"training done in {train_min:.1f} min (incl. evals); best val {best:.3f}")

# ---- test with best adapter ----
del model, inner, opt; torch.cuda.empty_cache()
base = AutoModelForCausalLM.from_pretrained(MID, dtype=DT).cuda()
model = PeftModel.from_pretrained(base, f"{OUT}/best_adapter").cuda(); inner = model.base_model.model
results = {}
for split in ["test", "test_ood"]:
    res = evaluate(load(split)); results[split] = res
    by_level = defaultdict(list)
    for r in res: by_level[r["level"]].append(r["ok"])
    log(f"{split}: {sum(r['ok'] for r in res)}/{len(res)} = {sum(r['ok'] for r in res)/len(res):.3f}")
    for lv, v in by_level.items(): log(f"   {lv:<18} {sum(v):>3}/{len(v)}")
json.dump(results, open(f"{OUT}/test_results.json", "w"), indent=1)
json.dump({"train_min": train_min, "best_val": best,
           "test": sum(r["ok"] for r in results["test"]), "test_ood": sum(r["ok"] for r in results["test_ood"])},
          open(f"{OUT}/summary.json", "w"), indent=1)
log("ALL DONE")
