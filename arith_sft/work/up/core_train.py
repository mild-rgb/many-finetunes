"""Job 2: control LoRAs, full fine-tune reference, base gradients, and format-separation tests.

Format (the "The answer is " prefill tokens) is NOT part of the functional update; how to separate it out of the 190
LoRAs is an open question. This job builds ground truth for that question and for the seed-noise question.

B1  masked-loss LoRAs, same recipe/init/data order as train_many.py LoRA k (seed k):
      ANS  seeds 0-23: loss on answer tokens only (sign, digits, ".", end) -> format-free twins of LoRAs 0-23
      P    seeds 0-11: loss on the prefill tokens only                    -> the format part alone
      DIG  seeds 0-11: loss on digit tokens only
B2  seed sources: INIT0 (init seed 0, order seeds 1-8), ORDER0 (order seed 0, init seeds 1-8), REP (init 0 / order 0
    twice, compared bit-for-bit with LoRA 00), FROZENA (A frozen at init, seeds 0-5).
B3  full fine-tune of the same 168 matrices (Adam, 50 steps, order seed 0) at lr 1e-6 / 3e-6 / 1e-5, then order seeds
    1 and 2 at the best lr (by val answer loss). Base gradients per module by token kind on 2,000 training examples.
Then: cross-Gram of all 190 + new adapters (per module), inner products of every dense object (full fine-tunes,
gradients raw and row-normalised, M190, INV, group means) with every adapter, function pass of everything new, and
format-separation candidates scored by answer loss, prefill loss and off-task drift against the ANS ground truth.

Usage: python core_train.py ADAPTER_DIR N OUT [--quick] [--weights PATH]
Needs OUT/../core_fs_dense.pt from core_fs.py (M190, INV), unless --quick. Uploads OUT to HF core_train/.
"""
import os, sys, json, re, time, math, random, gc
import numpy as np
import torch, torch.nn.functional as F
from safetensors.torch import load_file
from fslib import Base, Data, score, summary, Offtask, KINDS, ORDER, load_adapters

args = [a for a in sys.argv[1:] if not a.startswith("--")]
D, N, OUT = args[0], int(args[1]), args[2]
QUICK = "--quick" in sys.argv
WPATH = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else None
REPO = "mild-rgb/qwen2.5-0.5b-arith-lora"
DATA = "/content/arith_sft" if os.path.exists("/content/arith_sft") else os.path.dirname(os.path.abspath(__file__))
MID = os.environ.get("CORE_MID_PATH", "Qwen/Qwen2.5-0.5B-Instruct")
os.makedirs(f"{OUT}/adapters", exist_ok=True)
dev = "cuda" if torch.cuda.is_available() and (not QUICK or os.environ.get("QUICK_GPU")) else "cpu"
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
T0 = time.time(); R = {"N": N, "quick": QUICK}
def save_json(): json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)
def upload(msg):
    if QUICK: return
    from huggingface_hub import HfApi
    for k in range(5):
        try:
            HfApi().upload_folder(folder_path=OUT, path_in_repo="core_train", repo_id=REPO, commit_message=msg); log(f"uploaded: {msg}"); return
        except Exception as e:
            log(f"upload failed ({k}): {e!r}"[:300]); time.sleep(60 * (k + 1))

from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
tok = AutoTokenizer.from_pretrained(MID)

# ================================================================ training data: identical to train_many.py, plus token kinds
NEX, BS, LR, WARMUP, WD, CLIP, RK, ALPHA = (256, 32, 2e-4, 0.03, 0.01, 1.0, 16, 32) if QUICK else (6400, 128, 2e-4, 0.03, 0.01, 1.0, 16, 32)
PREFILL = "The answer is "; L = 40
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
if dev == "cuda":
    BF16 = torch.cuda.is_bf16_supported() and "T4" not in torch.cuda.get_device_name(0)
    DT = torch.bfloat16 if BF16 else torch.float16
else:
    BF16, DT = False, torch.float32
def prompt(q): return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n"
def load(name): return [json.loads(l) for l in open(f"{DATA}/{name}.jsonl")]
random.seed(42); train = load("train"); random.shuffle(train)
train = train[:NEX]
P = tok([prompt(r["messages"][0]["content"]) for r in train], add_special_tokens=False)["input_ids"]
PP = tok([prompt(r["messages"][0]["content"]) + PREFILL for r in train], add_special_tokens=False)["input_ids"]
A_ = tok([f"{r['ans']}.<|im_end|>\n" for r in train], add_special_tokens=False)["input_ids"]
ids = torch.full((NEX, L), tok.pad_token_id); lab = torch.full((NEX, L), -100); att = torch.zeros((NEX, L), dtype=torch.long)
kind = torch.full((NEX, L), -1)
for i in range(NEX):
    assert PP[i][:len(P[i])] == P[i]
    s = PP[i] + A_[i]
    ids[i, :len(s)] = torch.tensor(s); att[i, :len(s)] = 1; lab[i, len(P[i]):len(s)] = torch.tensor(s[len(P[i]):])
    for t in range(len(P[i]), len(s)):
        if t < len(PP[i]): kind[i, t] = 0
        else:
            txt = tok.decode([s[t]]); kind[i, t] = 1 if txt == "-" else 2 if txt.isdigit() else 3 if txt == "." else 4
MASKS = {"full": (0, 1, 2, 3, 4), "ans": (1, 2, 3, 4), "pre": (0,), "dig": (2,)}
LABS = {k: torch.where(torch.isin(kind, torch.tensor(v)), lab, torch.full_like(lab, -100)) for k, v in MASKS.items()}
assert torch.equal(LABS["full"], lab)
ids, att = ids.to(dev), att.to(dev); LABS = {k: v.to(dev) for k, v in LABS.items()}
steps = NEX // BS; warm = max(1, int(WARMUP * steps))
sched_fn = lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, steps - warm)))

def train_lora(name, init_seed, order_seed, mask="full", freeze_A=False):
    out = f"{OUT}/adapters/{name}"
    if os.path.exists(f"{out}/adapter_model.safetensors"): return
    t = time.time(); lab_ = LABS[mask]
    torch.manual_seed(init_seed)                                       # init of lora_A (as train_many.py)
    base = AutoModelForCausalLM.from_pretrained(MID, dtype=DT).to(dev); base.config.use_cache = False
    model = get_peft_model(base, LoraConfig(r=RK, lora_alpha=ALPHA, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=TARGETS))
    for p in model.parameters():
        if p.requires_grad: p.data = p.data.float()
    if freeze_A:
        for n_, p in model.named_parameters():
            if "lora_A" in n_: p.requires_grad = False
    inner = model.base_model.model; model.train()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=LR, weight_decay=WD, fused=(dev == "cuda"))
    scaler = torch.amp.GradScaler("cuda", enabled=(dev == "cuda" and not BF16))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, sched_fn)
    order = torch.randperm(NEX, generator=torch.Generator().manual_seed(order_seed)).to(dev)
    losses = []
    for step in range(steps):
        b = order[step * BS:(step + 1) * BS]
        x, y, a = ids[b], lab_[b], att[b]
        n = int(a.sum(1).max()); x, y, a = x[:, :n], y[:, :n], a[:, :n]
        with torch.autocast(dev, dtype=DT, enabled=(dev == "cuda")):
            h = inner.model(input_ids=x, attention_mask=a).last_hidden_state
            tgt = y[:, 1:]; msk = tgt != -100
            logits = inner.lm_head(h[:, :-1][msk])
        loss = F.cross_entropy(logits.float(), tgt[msk])
        scaler.scale(loss).backward(); scaler.unscale_(opt); torch.nn.utils.clip_grad_norm_(params, CLIP)
        scaler.step(opt); scaler.update(); opt.zero_grad(set_to_none=True); sched.step()
        losses.append(loss.item())
    model.save_pretrained(out)
    log(f"  {name}: loss(last 10) {np.mean(losses[-10:]):.4f} | {time.time() - t:.0f}s | total {(time.time() - T0) / 60:.1f} min")
    del model, inner, base, opt, params; gc.collect()
    if dev == "cuda": torch.cuda.empty_cache()

# ================================================================ B1 + B2: train the control LoRAs
G = {"ans": [(f"ans_{k:02d}", k, k, "ans", False) for k in range(2 if QUICK else 24)],
     "pre": [(f"pre_{k:02d}", k, k, "pre", False) for k in range(1 if QUICK else 12)],
     "dig": [(f"dig_{k:02d}", k, k, "dig", False) for k in range(1 if QUICK else 12)],
     "init0": [(f"init0_order{o}", 0, o, "full", False) for o in range(1, 2 if QUICK else 9)],
     "order0": [(f"order0_init{i}", i, 0, "full", False) for i in range(1, 2 if QUICK else 9)],
     "rep": [(f"rep{r}", 0, 0, "full", False) for r in range(1 if QUICK else 2)],
     "frozenA": [(f"frozenA_{k:02d}", k, k, "full", True) for k in range(1 if QUICK else 6)]}
for g, lst in G.items():
    log(f"B: training group {g} ({len(lst)})")
    for spec_ in lst: train_lora(*spec_)
    upload(f"core_train: adapters {g}")
NEW = [x[0] for lst in G.values() for x in lst]

# exact-repeat check against LoRA 00
ad0 = load_file(f"{D}/lora_00/adapter_model.safetensors")
R["rep_max_abs_diff"] = {n_: max(float((load_file(f"{OUT}/adapters/{n_}/adapter_model.safetensors")[k] - v).abs().max()) for k, v in ad0.items())
                         for n_, *_ in G["rep"]}
log(f"repeat (init 0, order 0) vs LoRA 00, max |diff|: {R['rep_max_abs_diff']}")
save_json()

# ================================================================ B3: full fine-tune of the 168 matrices + base gradients
log("B3: full fine-tunes")
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).to(dev); model.config.use_cache = False
mods = [m for m in ORDER]
for p in model.parameters(): p.requires_grad = False
Wp = {m: model.get_submodule(m).weight for m in mods}
W0 = {m: w.data.clone() for m, w in Wp.items()}
FT_STEPS = 2 if QUICK else steps
def full_ft(lr, order_seed):
    for m in mods: Wp[m].data.copy_(W0[m]); Wp[m].requires_grad = True
    params = list(Wp.values())
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=WD, fused=(dev == "cuda"))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: (s + 1) / warm if s < warm else 0.5 * (1 + math.cos(math.pi * (s - warm) / max(1, FT_STEPS - warm))))
    order = torch.randperm(NEX, generator=torch.Generator().manual_seed(order_seed)).to(dev); model.train()
    for step in range(FT_STEPS):
        b = order[step * BS:(step + 1) * BS]; x, y, a = ids[b], LABS["full"][b], att[b]
        n = int(a.sum(1).max()); x, y, a = x[:, :n], y[:, :n], a[:, :n]
        with torch.autocast(dev, dtype=DT, enabled=(dev == "cuda")):
            h = model.model(input_ids=x, attention_mask=a).last_hidden_state
            tgt = y[:, 1:]; msk = tgt != -100
            logits = model.lm_head(h[:, :-1][msk])
        loss = F.cross_entropy(logits.float(), tgt[msk]); loss.backward()
        torch.nn.utils.clip_grad_norm_(params, CLIP); opt.step(); opt.zero_grad(set_to_none=True); sched.step()
    dW = {m: (Wp[m].data - W0[m]).cpu() for m in mods}
    for m in mods: Wp[m].requires_grad = False; Wp[m].data.copy_(W0[m])
    del opt, params; gc.collect()
    if dev == "cuda": torch.cuda.empty_cache()
    return dW, float(loss)
FT = {}
for lr in ((1e-5,) if QUICK else (1e-6, 3e-6, 1e-5)):
    t = time.time(); FT[f"ft_lr{lr:g}_order0"], fl = full_ft(lr, 0); log(f"  full FT lr {lr:g}: final loss {fl:.4f} | {time.time() - t:.0f}s")

# base gradients by token kind (raw), on 2,000 training examples
log("B3: base gradients by token kind")
GK = {"prefill": (0,), "sign": (1,), "digit": (2,), "dotend": (3, 4)}
NG = 64 if QUICK else 2000
for m in mods: Wp[m].requires_grad = True
GR = {k: {m: torch.zeros_like(W0[m]) for m in mods} for k in GK}
model.eval()
for st in range(0, NG, BS):
    x, y, a = ids[st:st + BS], LABS["full"][st:st + BS], att[st:st + BS]
    kd = kind.to(dev)[st:st + BS]
    n = int(a.sum(1).max()); x, y, a, kd = x[:, :n], y[:, :n], a[:, :n], kd[:, :n]
    with torch.autocast(dev, dtype=DT, enabled=(dev == "cuda")):
        h = model.model(input_ids=x, attention_mask=a).last_hidden_state
        tgt = y[:, 1:]; kk = kd[:, 1:]; msk = tgt != -100
        lp = model.lm_head(h[:, :-1][msk]).float().log_softmax(-1)
    l = -lp.gather(1, tgt[msk][:, None])[:, 0]; kk = kk[msk]
    for gi, (gname, ks) in enumerate(GK.items()):
        sel = torch.isin(kk, torch.tensor(ks, device=dev))
        gs = torch.autograd.grad(l[sel].sum() / NG, [Wp[m] for m in mods], retain_graph=gi < len(GK) - 1)
        for m, g_ in zip(mods, gs): GR[gname][m] += g_
for m in mods: Wp[m].requires_grad = False
GR = {k: {m: v.cpu() for m, v in d.items()} for k, d in GR.items()}
del model, Wp, W0; gc.collect()
if dev == "cuda": torch.cuda.empty_cache()

# ================================================================ analysis: function pass, best lr, more orders
log("analysis: function pass")
if WPATH is None:
    from huggingface_hub import hf_hub_download
    WPATH = hf_hub_download(MID, "model.safetensors")
base = Base(WPATH, dev)
val, test = load("val"), load("test")
NV, NT = (30, 2) if QUICK else (500, 25)
tsel = []
for lv in sorted({r["level"] for r in test}): tsel += [r for r in test if r["level"] == lv][:NT]
rows = val[:NV] + tsel
VAL, TEST = torch.arange(len(rows)) < NV, torch.arange(len(rows)) >= NV
data = Data(tok, rows, dev); off = Offtask(tok, base)
R["fn"] = {}
def run(name, spec, keep=None):
    o = score(base, data, spec); r = {"all": summary(o), "val": summary(o, VAL), "test": summary(o, TEST), "drift": off.drift(spec)}
    R["fn"][name] = r
    if keep is not None: keep[name] = o
    return r
def dense(Dd, c=1.0): return {m: [("dense", Dd[m].to(dev), c)] for m in mods}
PERQ = {}
run("base", None, PERQ)
for name, dW in FT.items():
    r = run(name, dense(dW), PERQ); log(f"  {name}: answer {r['all']['answer']:.3f} exact {r['all']['exact']:.3f} prefill {r['all']['prefill']:.3f}")
best = min(FT, key=lambda n_: R["fn"][n_]["val"]["answer"]); blr = float(best.split("_lr")[1].split("_")[0]); R["ft_best_lr"] = blr
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).to(dev); model.config.use_cache = False
for p in model.parameters(): p.requires_grad = False
Wp = {m: model.get_submodule(m).weight for m in mods}; W0 = {m: w.data.clone() for m, w in Wp.items()}
for o_ in ((1,) if QUICK else (1, 2)):
    FT[f"ft_lr{blr:g}_order{o_}"], fl = full_ft(blr, o_)
    run(f"ft_lr{blr:g}_order{o_}", dense(FT[f"ft_lr{blr:g}_order{o_}"]), PERQ)
del model, Wp, W0; gc.collect()
if dev == "cuda": torch.cuda.empty_cache()
log(f"  best full-FT lr {blr:g}; order runs: " + " | ".join(f"{n_} {R['fn'][n_]['all']['answer']:.3f}" for n_ in FT if n_.startswith(f"ft_lr{blr:g}")))

# adapters: the 190 + new ones, as low-rank factors on the GPU
ads190, s = load_adapters(D, list(range(N)))
newads = [load_file(f"{OUT}/adapters/{n_}/adapter_model.safetensors") for n_ in NEW]
ALL = [f"lora_{k:02d}" for k in range(N)] + NEW; NA = len(ALL)
key = lambda m, w: f"base_model.model.{m}.lora_{w}.weight"
Acat = {m: torch.cat([a[key(m, "A")] for a in ads190 + newads]).float().to(dev) for m in mods}
Bcat = {m: (torch.cat([a[key(m, "B")] for a in ads190 + newads], 1).float() * s).to(dev) for m in mods}
del ads190, newads; gc.collect()
cols = lambda i: slice(i * RK, (i + 1) * RK)
IDX = {n_: i for i, n_ in enumerate(ALL)}
def mean_spec(names, c=1.0):
    ii = [IDX[n_] for n_ in names]; cc = torch.cat([torch.arange(i * RK, (i + 1) * RK) for i in ii]).to(dev)
    return {m: [("lr", Acat[m][cc], Bcat[m][:, cc], c / len(ii))] for m in mods}
for n_ in NEW:
    r = run(n_, mean_spec([n_]), PERQ)
log("  new adapters: " + " | ".join(f"{n_} {R['fn'][n_]['all']['answer']:.3f}/{R['fn'][n_]['all']['prefill']:.2f}" for n_ in NEW[:6]) + " ... (answer / prefill nll)")
GROUPS = {g: [x[0] for x in lst] for g, lst in G.items()}
GROUPS["full_0_23"] = [f"lora_{k:02d}" for k in range(len(G["ans"]))]
GROUPS["full_0_11"] = [f"lora_{k:02d}" for k in range(len(G["pre"]))]
GROUPS["all190"] = [f"lora_{k:02d}" for k in range(N)]
for g, names in GROUPS.items():
    for c in ((1.0,) if g not in ("ans", "all190") else (0.5, 1.0, 1.5, 2.0)):
        r = run(f"mean {g} x{c:g}", mean_spec(names, c))
    log(f"  mean {g}: answer {R['fn'][f'mean {g} x1']['all']['answer']:.3f} prefill {R['fn'][f'mean {g} x1']['all']['prefill']:.3f} drift {R['fn'][f'mean {g} x1']['drift']['kl']:.3f}")
save_json()

# ================================================================ dense objects: gram + inner products with every adapter
log("analysis: inner products")
# each dense object is a per-module getter (CPU tensors), so row-normalised gradients need no extra memory
dense_objs = {n_: (lambda d: lambda m: d[m])(dW) for n_, dW in FT.items()}
for k, d in GR.items():
    dense_objs[f"grad_{k}"] = (lambda d: lambda m: -d[m])(d)                                     # descent direction
    dense_objs[f"grad_{k}_rownorm"] = (lambda d: lambda m: -d[m] / (d[m].norm(dim=1, keepdim=True) + 1e-12))(d)
DENSE = f"{os.path.dirname(OUT.rstrip('/'))}/core_fs_dense.pt"
if not QUICK and not os.path.exists(DENSE): log(f"WARNING: {DENSE} missing (job 1 failed?); skipping M190/INV inner products")
if not QUICK and os.path.exists(DENSE):
    dd = torch.load(DENSE)
    for n_ in ("M190", "INV"): dense_objs[n_] = (lambda d: lambda m: d[m])(dd[n_])
if "M190" not in dense_objs:      # job 1 has not run yet: build the plain mean of the 190 from the adapters, module by module
    dense_objs["M190"] = lambda m: (Bcat[m][:, :N * RK] @ Acat[m][:N * RK] / N).cpu()
DN = list(dense_objs)
IPd = np.zeros((len(DN), NA, len(mods)), np.float32)       # <dense object, adapter i> per module
DD = np.zeros((len(DN), len(DN), len(mods)), np.float32)   # dense-dense inner products per module
XG = np.zeros((len(mods), NA, NA), np.float32)             # adapter cross-Gram per module
for j, m in enumerate(mods):
    A, B = Acat[m].double(), Bcat[m].double()
    XG[j] = ((A @ A.T) * (B.T @ B)).view(NA, RK, NA, RK).sum((1, 3)).cpu().numpy()
    Xs = torch.stack([dense_objs[n_](m).to(dev).double() for n_ in DN])                          # [nd, out, in]
    IPd[:, :, j] = ((Xs @ A.T) * B[None]).view(len(DN), -1, NA, RK).sum((1, 3)).cpu().numpy()
    Xf = Xs.reshape(len(DN), -1); DD[:, :, j] = (Xf @ Xf.T).cpu().numpy()
    del A, B, Xs, Xf
np.savez(f"{OUT}/cross_gram.npz", XG=XG, names=np.array(ALL), mods=np.array(mods))
np.savez(f"{OUT}/dense_ip.npz", IP=IPd, DD=DD, dense_names=np.array(DN), adapter_names=np.array(ALL), mods=np.array(mods))
def dcos(a, b): return float(DD[DN.index(a), DN.index(b)].sum() / math.sqrt(DD[DN.index(a), DN.index(a)].sum() * DD[DN.index(b), DN.index(b)].sum()))
if "M190" in DN:
    R["cos_with_M190"] = {n_: dcos(n_, "M190") for n_ in DN}
    # <dense, M> estimated without bias as the mean of <dense, dW_i> over the 190 (noise averages out)
    S_core = np.load(f"{D}/gram.npz")["K"][:N, :N][~np.eye(N, dtype=bool)].mean() if os.path.exists(f"{D}/gram.npz") else float("nan")
    R["unbiased_cos_with_core"] = {n_: float(IPd[DN.index(n_), :N].sum(1).mean() / math.sqrt(DD[DN.index(n_), DN.index(n_)].sum()
                                                                                              * S_core))
                                   for n_ in DN}
    log("  cos with M190: " + " | ".join(f"{k} {v:.3f}" for k, v in R["cos_with_M190"].items()))
def gstats(names_a, names_b=None):
    ia = [IDX[n_] for n_ in names_a]; ib = ia if names_b is None else [IDX[n_] for n_ in names_b]
    K = XG.astype(np.float64).sum(0)
    sub = K[np.ix_(ia, ib)]
    if names_b is None:
        off_ = (sub.sum() - np.trace(sub)) / (len(ia) * (len(ia) - 1)); return {"E": float(np.trace(sub) / len(ia)), "S": float(off_)}
    return {"cross": float(sub.mean())}
R["gram_groups"] = {g: gstats(names) for g, names in GROUPS.items() if len(names) > 1}
R["gram_cross"] = {"ans|full_0_23": gstats(GROUPS["ans"], GROUPS["full_0_23"]), "pre|full_0_11": gstats(GROUPS["pre"], GROUPS["full_0_11"]),
                   "ans|pre": gstats(GROUPS["ans"], GROUPS["pre"]), "dig|ans": gstats(GROUPS["dig"], GROUPS["ans"])}
K = XG.astype(np.float64).sum(0)
def paired(a, b):
    cs = []
    for k in range(N):
        na, nb = f"{a}_{k:02d}", (f"lora_{k:02d}" if b == "full" else f"{b}_{k:02d}")
        if na in IDX and nb in IDX: cs.append(K[IDX[na], IDX[nb]] / math.sqrt(K[IDX[na], IDX[na]] * K[IDX[nb], IDX[nb]]))
    return {"cos": float(np.mean(cs)), "n": len(cs)}
R["paired_cos"] = {f"{a}|{b}": paired(a, b) for a, b in (("ans", "full"), ("pre", "full"), ("dig", "full"), ("ans", "pre"), ("dig", "ans"), ("frozenA", "full"))}
R["seed_sources"] = {"init0 (same init, diff order)": gstats(GROUPS["init0"] + ["lora_00"]),
                     "order0 (same order, diff init)": gstats(GROUPS["order0"] + ["lora_00"])}
log(f"  paired cos: {R['paired_cos']} | seed sources: {R['seed_sources']}")
save_json(); upload("core_train: grams + function pass")

# ================================================================ format separation candidates (ground truth: ANS twins)
log("analysis: format separation")
def gmean(names):          # mean update of a set of adapters, dense, on the CPU
    ii = [IDX[n_] for n_ in names]; cc = torch.cat([torch.arange(i * RK, (i + 1) * RK) for i in ii]).to(dev)
    return {m: (Bcat[m][:, cc] @ Acat[m][cc] / len(ii)).cpu() for m in mods}
Pbar, Mfull, ANSbar = gmean(GROUPS["pre"]), gmean(GROUPS["all190"]), gmean(GROUPS["ans"])
npre = len(G["pre"])
def paired_diff(m):
    return sum(Bcat[m][:, cols(IDX[f"lora_{k:02d}"])] @ Acat[m][cols(IDX[f"lora_{k:02d}"])]
               - Bcat[m][:, cols(IDX[f"pre_{k:02d}"])] @ Acat[m][cols(IDX[f"pre_{k:02d}"])] for k in range(npre)).cpu() / npre
def grad_proj(kk):
    def f(m):
        U = torch.linalg.svd(GR["prefill"][m].to(dev), full_matrices=False)[0][:, :kk].cpu()
        return Mfull[m] - U @ (U.T @ Mfull[m])
    return f
cands = {   # name -> per-module builder (CPU)
    "M190": lambda m: Mfull[m],
    "M190 - Pbar": lambda m: Mfull[m] - Pbar[m],
    "M190 - 0.5 Pbar": lambda m: Mfull[m] - 0.5 * Pbar[m],
    "M190 minus its projection on Pbar (per module)": lambda m: Mfull[m] - (Mfull[m] * Pbar[m]).sum() / (Pbar[m] ** 2).sum().clamp(min=1e-30) * Pbar[m],
    "paired mean(full_k - pre_k)": paired_diff,
    "M190 minus prefill-gradient top-4 output dirs": grad_proj(4),
    "M190 minus prefill-gradient top-16 output dirs": grad_proj(16),
}
def wcos(X, Y): return float(sum((X[m] * Y[m]).sum() for m in mods) / math.sqrt(sum((X[m] ** 2).sum() for m in mods) * sum((Y[m] ** 2).sum() for m in mods)))
R["format_sep"] = {}
for name, fn in cands.items():
    X = {m: fn(m) for m in mods}
    r = run(f"sep: {name}", dense(X))
    R["format_sep"][name] = {"cos_with_ANS_mean": wcos(X, ANSbar), "cos_with_Pbar": wcos(X, Pbar), "answer": r["all"]["answer"],
                             "prefill": r["all"]["prefill"], "exact": r["all"]["exact"], "drift": r["drift"]["kl"]}
    log(f"  {name}: cos(ANS) {R['format_sep'][name]['cos_with_ANS_mean']:.3f} cos(P) {R['format_sep'][name]['cos_with_Pbar']:.3f} | "
        f"answer {r['all']['answer']:.3f} prefill {r['all']['prefill']:.3f} drift {r['drift']['kl']:.3f}")
r = R["fn"]["mean ans x1"]; R["format_sep"]["(target) mean of ANS twins"] = {"answer": r["all"]["answer"], "prefill": r["all"]["prefill"],
                                                                             "exact": r["all"]["exact"], "drift": r["drift"]["kl"]}

# gradient directions as updates, scaled to the norm of M190
nM = math.sqrt(sum((Mfull[m] ** 2).sum() for m in mods))
for n_ in [x for x in DN if x.startswith("grad_")]:
    X = {m: dense_objs[n_](m).to(dev) for m in mods}; c0 = nM / math.sqrt(sum((X[m] ** 2).sum() for m in mods))
    for c in (0.5, 1, 2): run(f"{n_} (norm of M190) x{c}", dense(X, c0 * c))
    del X
log("  gradient directions: " + " | ".join(f"{n_} {R['fn'][f'{n_} (norm of M190) x1']['all']['answer']:.3f}" for n_ in DN if n_.startswith("grad_")))

# save: per-question results, full-FT and gradient top-64 SVDs
np.savez(f"{OUT}/func_new.npz", names=np.array(list(PERQ)), nll=np.stack([PERQ[k]["nll"].numpy() for k in PERQ]),
         exact=np.stack([PERQ[k]["exact"].numpy() for k in PERQ]), is_val=VAL.numpy())
sv = {}
for n_, X in dense_objs.items():
    if n_ in ("M190", "INV"): continue
    for m in mods:
        U, S_, Vh = torch.linalg.svd(X(m).to(dev).float(), full_matrices=False)
        sv[f"{n_}|{m}|U"] = U[:, :64].half().cpu().numpy(); sv[f"{n_}|{m}|S"] = S_.cpu().numpy(); sv[f"{n_}|{m}|V"] = Vh[:64].half().cpu().numpy()
np.savez(f"{OUT}/dense_svd64.npz", **sv)
save_json()
log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")
upload("core_train: all")
