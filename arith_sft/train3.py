"""Train toward 100% on val (train2.py + --ema: evaluate/save an exponential moving average of the weights): fresh data stream, adaptive difficulty, LoRA or full fine-tune.

- Data: generated on the fly (same distribution and phrasings as make_dataset.py), never any (a, op, b) that is in
  val, test, test_ood or the dev set. Cells = (op, digit lengths) as in val ("3d*2d", "2d quotient /1d", ...).
- Adaptive sampling: every eval, cell weights = MIX * uniform + (1 - MIX) * (dev error of the cell), so training
  goes where the model fails. Driven by a separate DEV set (fresh, 4000 questions), not by val.
- Eval (dev + full val 2000): baseline protocol (no system prompt, prefill "The answer is ", greedy, 10 tokens,
  first integer). Per-cell accuracy, per-question outputs at the end, mean log-prob of the correct answer tokens.
- Tokenization fix for negatives: prompt+prefill and answer tokenized separately.

Usage: python train2.py OUT --mode lora|full [--r 16] [--steps 3000] [--lr 2e-4] [--bs 128] [--eval_every 250]
                             [--init_adapter DIR] [--mix 0.3] [--seed 0] [--minutes 0]
"""
import os, sys, json, re, time, math, random, argparse
import torch, torch.nn.functional as F
from collections import defaultdict
from transformers import AutoTokenizer, AutoModelForCausalLM

ap = argparse.ArgumentParser()
ap.add_argument("out"); ap.add_argument("--mode", default="lora"); ap.add_argument("--r", type=int, default=16)
ap.add_argument("--alpha", type=float, default=None); ap.add_argument("--steps", type=int, default=3000)
ap.add_argument("--lr", type=float, default=2e-4); ap.add_argument("--bs", type=int, default=128)
ap.add_argument("--eval_every", type=int, default=250); ap.add_argument("--init_adapter", default=None)
ap.add_argument("--init_full", default=None); ap.add_argument("--mix", type=float, default=0.3)
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--warmup", type=int, default=100)
ap.add_argument("--decay_frac", type=float, default=0.2); ap.add_argument("--minutes", type=float, default=0)
ap.add_argument("--wd", type=float, default=0.01); ap.add_argument("--layers", default=None)
ap.add_argument("--ema", type=float, default=0.0)
args = ap.parse_args()
OUT = args.out; os.makedirs(OUT, exist_ok=True)
MID = "Qwen/Qwen2.5-0.5B-Instruct"; PREFILL = "The answer is "; DATA = "/content/arith_sft"
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
json.dump(vars(args), open(f"{OUT}/args.json", "w"), indent=1)
dev_name = torch.cuda.get_device_name(0)
BF16 = torch.cuda.is_bf16_supported() and "T4" not in dev_name
DT = torch.bfloat16 if BF16 else torch.float16
rng = random.Random(args.seed); torch.manual_seed(args.seed)

# ---------------------------------------------------------------- cells and generators
CELLS = {}
for x in range(1, 6):
    for y in range(1, 6):
        CELLS[f"{x}d+{y}d"] = ("+", x, y); CELLS[f"{x}d-{y}d"] = ("-", x, y)
for x in range(1, 4):
    for y in range(1, 4):
        CELLS[f"{x}d*{y}d"] = ("*", x, y)
for x in range(1, 5):
    for y in range(1, 3):
        CELLS[f"{x}d quotient /{y}d"] = ("/", x, y)
NAMES = list(CELLS)
VARIANTS = ["What is {a} {op} {b}?", "what is {a} {op} {b}", "Calculate {a}{op}{b}.", "Compute {a} {op} {b}", "{a}{op}{b}=?"]
def num(d, r): return r.randint(0, 9) if d == 1 else r.randint(10 ** (d - 1), 10 ** d - 1)
def make(cell, r):
    op, x, y = CELLS[cell]
    if op == "/":
        b = max(1, num(y, r)); q = num(x, r); return b * q, op, b, q
    a, b = num(x, r), num(y, r)
    return a, op, b, {"+": a + b, "-": a - b, "*": a * b}[op]
def load(name): return [json.loads(l) for l in open(f"{DATA}/{name}.jsonl")]
val, test, ood = load("val"), load("test"), load("test_ood")
seen = {(r["a"], r["op"], r["b"]) for s in (val, test, ood) for r in s}
# dev set: fresh, fixed seed, canonical wording, ~60 per cell
drng = random.Random(12345); dev = []
for c in NAMES:
    n = tries = 0
    while n < 60 and tries < 3000:
        tries += 1
        a, op, b, ans = make(c, drng)
        if (a, op, b) in seen: continue
        seen.add((a, op, b)); n += 1
        dev.append({"messages": [{"role": "user", "content": f"what is {a}{op}{b}"}], "ans": ans, "level": c, "op": op})
log(f"GPU {dev_name} | {DT} | mode {args.mode} r {args.r} | dev {len(dev)} | val {len(val)} | cells {len(NAMES)}")

# ---------------------------------------------------------------- model
tok = AutoTokenizer.from_pretrained(MID)
if args.mode == "full":
    model = AutoModelForCausalLM.from_pretrained(args.init_full or MID, dtype=torch.float32).cuda()
    inner = model; params = [p for p in model.parameters() if p.requires_grad]
else:
    from peft import LoraConfig, get_peft_model, PeftModel
    base = AutoModelForCausalLM.from_pretrained(MID, dtype=DT).cuda()
    if args.init_adapter:
        model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
    else:
        layers = None if not args.layers else list(range(*map(int, args.layers.split("-"))))
        model = get_peft_model(base, LoraConfig(r=args.r, lora_alpha=args.alpha or 2 * args.r, lora_dropout=0.0,
                task_type="CAUSAL_LM", layers_to_transform=layers,
                target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    inner = model.base_model.model; params = [p for p in model.parameters() if p.requires_grad]
model.config.use_cache = False
log(f"trainable {sum(p.numel() for p in params) / 1e6:.1f}M")
opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=args.wd, fused=True)
scaler = torch.amp.GradScaler("cuda", enabled=not BF16)
ema = [p.detach().clone() for p in params] if args.ema > 0 else None
class use_ema:
    """Swap the EMA weights in for evaluation/saving, then swap back."""
    def __enter__(self):
        if ema is not None:
            self.bak = [p.detach().clone() for p in params]
            for p, e in zip(params, ema): p.data.copy_(e)
    def __exit__(self, *a):
        if ema is not None:
            for p, b in zip(params, self.bak): p.data.copy_(b)
            del self.bak
S = args.steps; dstart = int(S * (1 - args.decay_frac))
sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / args.warmup) if s < dstart
        else max(0.0, (S - s) / max(1, S - dstart)))

def prompt(q): return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
def batch(weights):
    cells = rng.choices(NAMES, weights=weights, k=args.bs); qs, ans = [], []
    for c in cells:
        for t_ in range(200):
            a, op, b, y = make(c, rng)
            if (a, op, b) not in seen: break
            if t_ % 20 == 19: c = rng.choices(NAMES, weights=weights)[0]
        t = f"what is {a}{op}{b}" if rng.random() < 0.6 else rng.choice(VARIANTS).format(a=a, op=op, b=b)
        qs.append(t); ans.append(y)
    P = tok([prompt(q) for q in qs], add_special_tokens=False)["input_ids"]
    PP = tok([prompt(q) + PREFILL for q in qs], add_special_tokens=False)["input_ids"]
    A = tok([f"{y}.<|im_end|>\n" for y in ans], add_special_tokens=False)["input_ids"]
    L = max(len(pp) + len(a) for pp, a in zip(PP, A))
    ids = torch.full((args.bs, L), tok.pad_token_id); lab = torch.full((args.bs, L), -100); att = torch.zeros((args.bs, L), dtype=torch.long)
    for i, (p, pp, a) in enumerate(zip(P, PP, A)):
        s = pp + a; ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; lab[i, len(p):len(s)] = torch.tensor(s[len(p):])
    return ids.cuda(), lab.cuda(), att.cuda()

def parse(s):
    m = re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",", "")) if m else None
@torch.no_grad()
def evaluate(rows, bs=500, keep=False):
    model.eval(); model.config.use_cache = True; tok.padding_side = "left"; res = []; lp_sum = 0.0
    for i in range(0, len(rows), bs):
        ch = rows[i:i + bs]
        pr = [prompt(r["messages"][0]["content"]) + PREFILL for r in ch]
        enc = tok(pr, return_tensors="pt", padding=True, add_special_tokens=False).to("cuda")
        with torch.autocast("cuda", dtype=DT):
            g = model.generate(**enc, max_new_tokens=10, do_sample=False, pad_token_id=tok.pad_token_id)
            # log-prob of the correct answer tokens (teacher forced)
            A = tok([f"{r['ans']}." for r in ch], add_special_tokens=False)["input_ids"]
            PI = tok(pr, add_special_tokens=False)["input_ids"]
            for s0 in range(0, len(ch), 125):
                full = [p + a for p, a in zip(PI[s0:s0 + 125], A[s0:s0 + 125])]; As = A[s0:s0 + 125]
                Lm = max(map(len, full)); x = torch.full((len(full), Lm), tok.pad_token_id); m = torch.zeros_like(x)
                for j, f in enumerate(full): x[j, Lm - len(f):] = torch.tensor(f); m[j, Lm - len(f):] = 1
                x, m = x.cuda(), m.cuda(); pos = (m.cumsum(-1) - 1).clamp(min=0)
                K = max(map(len, As)) + 1
                lg = model(input_ids=x, attention_mask=m, position_ids=pos, logits_to_keep=K).logits.float()
                lps = torch.log_softmax(lg[:, :-1], -1).gather(-1, x[:, -(K - 1):, None])[..., 0]
                for j, a in enumerate(As):
                    lp_sum += float(lps[j, -len(a):].sum())
        for r, s in zip(ch, g):
            out = tok.decode(s[enc.input_ids.shape[1]:], skip_special_tokens=True); p = parse(out)
            res.append({"q": r["messages"][0]["content"], "level": r["level"], "ans": r["ans"], "out": out, "ok": p == r["ans"]})
    model.train(); model.config.use_cache = False
    cell = defaultdict(list)
    for x_ in res: cell[x_["level"]].append(x_["ok"])
    acc = {k: sum(v) / len(v) for k, v in cell.items()}
    return sum(x_["ok"] for x_ in res) / len(res), acc, lp_sum / len(rows), (res if keep else None)

def save(tag):
    d = f"{OUT}/{tag}"
    if args.mode == "full":
        model.save_pretrained(d, safe_serialization=True)
    else:
        model.save_pretrained(d)

# ---------------------------------------------------------------- train
weights = [1.0] * len(NAMES); best = -1; T0 = time.time(); losses = []
curve = open(f"{OUT}/curve.jsonl", "a")
def do_eval(step):
    global weights, best
    t = time.time()
    with use_ema():
        da, dacc, dlp, _ = evaluate(dev); va, vacc, vlp, _ = evaluate(val)
        if va > best:
            best = va; save("best"); log(f"  best val {best:.4f} saved" + (" (EMA)" if ema is not None else ""))
    err = [1 - dacc.get(c, 1.0) for c in NAMES]; se = sum(err) or 1
    weights = [args.mix / len(NAMES) + (1 - args.mix) * e / se for e in err]
    worst = sorted(vacc.items(), key=lambda kv: kv[1])[:6]
    rec = {"step": step, "examples": step * args.bs, "loss": sum(losses) / max(1, len(losses)), "dev": da, "val": va,
           "dev_lp": dlp, "val_lp": vlp, "val_cells": vacc, "min": (time.time() - T0) / 60, "eval_s": time.time() - t}
    curve.write(json.dumps(rec) + "\n"); curve.flush()
    log(f"step {step:5d} ex {step * args.bs:8d} loss {rec['loss']:.4f} | dev {da:.4f} val {va:.4f} lp {vlp:.3f} | "
        f"worst {[(k, round(v, 2)) for k, v in worst]} | {rec['min']:.1f} min")
    losses.clear()
do_eval(0)
model.train()
for step in range(1, S + 1):
    x, y, a = batch(weights)
    with torch.autocast("cuda", dtype=DT):
        h = inner.model(input_ids=x, attention_mask=a).last_hidden_state
        tgt = y[:, 1:]; mask = tgt != -100
        logits = inner.lm_head(h[:, :-1][mask])
    loss = F.cross_entropy(logits.float(), tgt[mask])
    scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, 1.0)
    scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
    if ema is not None:
        d = min(args.ema, (1 + step) / (10 + step))
        torch._foreach_mul_(ema, d); torch._foreach_add_(ema, [p.detach() for p in params], alpha=1 - d)
    losses.append(loss.item())
    stop = args.minutes and (time.time() - T0) / 60 > args.minutes
    if step % args.eval_every == 0 or step == S or stop:
        do_eval(step)
    if stop:
        log(f"time limit {args.minutes} min reached at step {step}"); break
with use_ema():
    save("final")
    va, vacc, vlp, res = evaluate(val, keep=True)
json.dump({"val": va, "val_cells": vacc, "val_lp": vlp, "per_question": res}, open(f"{OUT}/final_val.json", "w"))
log(f"final val {va:.4f} | best {best:.4f} | ALL DONE {(time.time() - T0) / 60:.1f} min")
