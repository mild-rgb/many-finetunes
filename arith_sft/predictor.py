"""Predictors on LoRA weights (the "train a predictor, then analyse it" trick), applied to the step-halving LoRAs.

1,274 LoRAs: 350 / 294 / 231 / 199 / 200 trained for 3 / 6 / 12 / 25 / 50 steps (seed k = same A init and data order at
every step count). Every LoRA is one row; the columns are things computed from its weights only. Three questions:
  1. can the step count be read off a LoRA's weights once its size is removed, and which part of the weights says it;
  2. among LoRAs with the SAME step count, can the weights predict how well the LoRA does arithmetic;
  3. do the directions the predictors rely on change accuracy when patched into the shared update G.

Stages (python predictor.py OUT stage ...):
  labels   every LoRA merged into the model and scored on the 2,000 validation questions with one teacher-forced pass:
           per question the loss of the right answer (-log P of the tokens of "ANS.") and whether greedy decoding would
           get it right (every answer token is the argmax, and the token after the last digit is not another digit).
           Checked against real greedy generation on a few LoRAs.                      -> loss.npy, ok.npy, labels.jsonl
  gram     per module, four [N, N] tables between all pairs of LoRAs, from the low-rank factors (no dense matrices):
             lin  <dW_i, dW_j>                       (raw update; the kernel of a predictor linear in dW)
             out  <dW_i dW_i^T, dW_j dW_j^T>         (output side second moment; the quadratic classifier's kernel)
             in   <dW_i^T dW_i, dW_j^T dW_j>         (input side second moment)
             a    ||A_i A_j^T||^2                    (the A matrices alone: overlap of the two input windows)
           with dW = (alpha / r) B A.                                                   -> gram/{module}_{lin,out,in,a}.npy
  spectrum the 16 singular values of every LoRA's update in every module (its shape, no directions) -> spectrum.npy
The later stages (fit, matrix, patch) are in predictor_fit.py and predictor_patch.py.

Env: ADAPTERS (folder with steps03/ steps06/ steps12/ steps25/ many190/ steps50_extra/), ARITH_DATA (val.jsonl).
"""
import os, sys, json, re, time
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
from safetensors.torch import load_file

OUT = sys.argv[1]; STAGES = sys.argv[2:]
DATA = os.environ.get("ARITH_DATA", "/content/arith_sft")
ROOT = os.environ.get("ADAPTERS", "/content/hfdl")
MID = "Qwen/Qwen2.5-0.5B-Instruct"
STEPS = [3, 6, 12, 25, 50]
NLORA = {3: 350, 6: 294, 12: 231, 25: 199, 50: 200}
SUB = int(os.environ.get("SUB", 0))                      # SUB=k: only the first k seeds per step count (to test the code)
if SUB: NLORA = {s: min(n, SUB) for s, n in NLORA.items()}
def adir(s, k):
    d = {3: "steps03", 6: "steps06", 12: "steps12", 25: "steps25"}.get(s) or ("many190" if k < 190 else "steps50_extra")
    return f"{ROOT}/{d}/lora_{k:02d}"
INDEX = [(s, k) for s in STEPS for k in range(NLORA[s])]          # row -> (steps, seed)
N = len(INDEX)
ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
NL = 24
names = [f"layers.{l}.{t}" for l in range(NL) for t in ORDER]
cfg = json.load(open(f"{adir(3, 0)}/adapter_config.json")); SCALE = cfg["lora_alpha"] / cfg["r"]; RANK = cfg["r"]
KA = lambda n: f"base_model.model.model.{n}.lora_A.weight"
KB = lambda n: f"base_model.model.model.{n}.lora_B.weight"
os.makedirs(OUT, exist_ok=True)
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
T0 = time.time()
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
json.dump({"index": INDEX, "names": names, "scale": SCALE, "r": RANK}, open(f"{OUT}/index.json", "w"))


def stage_labels():
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import transformers; transformers.logging.set_verbosity_error()
    tok = AutoTokenizer.from_pretrained(MID)
    model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).cuda().eval()
    val = [json.loads(l) for l in open(f"{DATA}/val.jsonl")]
    T = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    PROMPT = lambda r: f"<|im_start|>user\n{r['messages'][0]['content']}<|im_end|>\n<|im_start|>assistant\nThe answer is "
    P = [T(PROMPT(r)) for r in val]; A = [T(f"{r['ans']}.") for r in val]
    isdigit = torch.tensor([bool(re.match(r"\d", tok.decode([i]))) for i in range(len(tok))]).cuda()
    BS = 500; tb = []
    for i in range(0, len(val), BS):
        p, a = P[i:i + BS], A[i:i + BS]; n = max(len(x) + len(y) for x, y in zip(p, a)); La = max(len(y) for y in a)
        ids = torch.full((len(p), n), tok.pad_token_id); att = torch.zeros((len(p), n), dtype=torch.long)
        m = torch.zeros((len(p), La), dtype=torch.bool)
        for b, (x, y) in enumerate(zip(p, a)):
            s = x + y; ids[b, n - len(s):] = torch.tensor(s); att[b, n - len(s):] = 1; m[b, La - len(y):] = True
        tb.append((ids.cuda(), att.cuda(), m.cuda(), La))
    def tf():
        """Per question: loss of "ANS." and whether greedy decoding gives ANS."""
        Ls, Os = [], []
        for ids, att, m, La in tb:
            h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, -La - 1:-1]
            lg = model.lm_head(h).float(); tgt = ids[:, -La:]
            lp = torch.log_softmax(lg, -1).gather(2, tgt[..., None])[..., 0]
            Ls.append(-(lp * m).sum(1))
            am = lg.argmax(-1); right = (am == tgt) | ~m
            right[:, -1] = ~isdigit[am[:, -1]]                   # the "." slot: anything but another digit ends the number
            Os.append(right.all(1))
        return torch.cat(Ls).cpu().numpy(), torch.cat(Os).cpu().numpy()
    # greedy generation exactly as eval_g.py, to check the teacher-forced shortcut
    ex = P; gb = []
    for i in range(0, len(ex), 1000):
        ch = ex[i:i + 1000]; n = max(len(e) for e in ch)
        ids = torch.full((len(ch), n), tok.pad_token_id); att = torch.zeros((len(ch), n), dtype=torch.long)
        for b, e in enumerate(ch): ids[b, n - len(e):] = torch.tensor(e); att[b, n - len(e):] = 1
        gb.append((ids.cuda(), att.cuda()))
    def parse(s):
        m = re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",", "")) if m else None
    def greedy():
        ok = []; i = 0
        for ids, att in gb:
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
    def mod(n):
        m = model.model
        for p in n.split("."): m = getattr(m, p)
        return m
    W0 = {n: mod(n).weight.detach().clone() for n in names}
    l0, o0 = tf(); g0 = greedy()
    log(f"base: greedy {g0.mean():.4f} | teacher-forced {o0.mean():.4f} | disagree on {(g0 != o0).sum()} questions | loss {l0.mean():.4f}")
    np.save(f"{OUT}/base_loss.npy", l0); np.save(f"{OUT}/base_ok.npy", g0)
    loss = np.zeros((N, len(val)), np.float32); ok = np.zeros((N, len(val)), bool)
    CHECK = {i for i, (s, k) in enumerate(INDEX) if k in (0, 1, 2, 3, 100)}; dis = []
    ex_ = ThreadPoolExecutor(8); futs = {}
    def get(i):
        for j in range(i, min(i + 16, N)):
            if j not in futs: futs[j] = ex_.submit(load_file, f"{adir(*INDEX[j])}/adapter_model.safetensors")
        return futs.pop(i).result()
    for i, (s, k) in enumerate(INDEX):
        ad = get(i)
        for n in names: mod(n).weight.copy_(W0[n] + SCALE * (ad[KB(n)].cuda() @ ad[KA(n)].cuda()))
        loss[i], ok[i] = tf()
        if i in CHECK:
            g = greedy(); dis.append((g != ok[i]).sum()); log(f"  check steps {s} seed {k}: greedy {g.mean():.4f} teacher-forced {ok[i].mean():.4f} disagree {dis[-1]}")
        if i % 50 == 0: log(f"labels {i}/{N} steps {s} seed {k}: acc {ok[i].mean():.4f} loss {loss[i].mean():.4f}")
    np.save(f"{OUT}/loss.npy", loss); np.save(f"{OUT}/ok.npy", ok)
    grp = np.array([{"+": "add", "*": "mul", "/": "div"}.get(r["op"]) or ("sub_neg" if r["ans"] < 0 else "sub_pos") for r in val])
    with open(f"{OUT}/labels.jsonl", "w") as f:
        for i, (s, k) in enumerate(INDEX):
            r = {"steps": s, "seed": k, "acc": float(ok[i].mean()), "loss": float(loss[i].mean())}
            for g in ["add", "sub_pos", "sub_neg", "mul", "div"]:
                r[f"acc_{g}"] = float(ok[i][grp == g].mean()); r[f"loss_{g}"] = float(loss[i][grp == g].mean())
            f.write(json.dumps(r) + "\n")
    json.dump({"groups": grp.tolist(), "check_disagree": [int(x) for x in dis], "base_acc": float(g0.mean()), "base_loss": float(l0.mean())},
              open(f"{OUT}/labels_meta.json", "w"))
    log(f"labels done; greedy vs teacher-forced disagreements per checked LoRA (of 2000): mean {np.mean(dis):.1f} max {max(dis)}")


def load_all():
    with ThreadPoolExecutor(16) as ex:
        ads = list(ex.map(lambda sk: load_file(f"{adir(*sk)}/adapter_model.safetensors"), INDEX))
    log(f"{N} adapters in memory"); return ads

def factors(ads, n):
    """A [N, r, in], B [N, out, r] on the GPU, with alpha/r folded into B."""
    A = torch.stack([ad[KA(n)] for ad in ads]).cuda().float(); B = torch.stack([ad[KB(n)] for ad in ads]).cuda().float() * SCALE
    return A, B

def psd_sqrt(S):
    """M with M M^T = S for a batch of small PSD matrices (float64)."""
    w, V = torch.linalg.eigh(S); return V * w.clamp_min(0).sqrt()[:, None, :]

def blocks(X, Y=None):
    """Sum of X*Y (or X*X) over each [r, r] block of an [N r, N r] matrix -> [N, N] float64."""
    Z = X * (X if Y is None else Y)
    return Z.view(N, RANK, N, RANK).double().sum((1, 3))

def stage_gram():
    os.makedirs(f"{OUT}/gram", exist_ok=True); ads = load_all()
    for mi, n in enumerate(names):
        if os.path.exists(f"{OUT}/gram/{mi:03d}_in.npy"): continue
        A, B = factors(ads, n)
        Af = A.reshape(N * RANK, -1); Bf = B.permute(1, 0, 2).reshape(B.shape[1], N * RANK)
        AA = Af @ Af.T; BB = Bf.T @ Bf                                   # [N r, N r]: all A_i A_j^T and B_i^T B_j blocks
        Klin = blocks(BB, AA); Ka = blocks(AA)                           # Ka: ||A_i A_j^T||^2, the input windows alone
        ia = torch.arange(N, device="cuda")
        Sa = AA.view(N, RANK, N, RANK)[ia, :, ia, :].double(); Sb = BB.view(N, RANK, N, RANK)[ia, :, ia, :].double()   # A_i A_i^T, B_i^T B_i
        del AA, BB
        Bp = torch.bmm(B.double(), psd_sqrt(Sa)).float().permute(1, 0, 2).reshape(B.shape[1], N * RANK)    # B_i (A_i A_i^T)^1/2
        Kout = blocks(Bp.T @ Bp); del Bp
        Ap = torch.bmm(psd_sqrt(Sb).transpose(1, 2), A.double()).float().reshape(N * RANK, -1)             # (B_i^T B_i)^1/2 A_i
        Kin = blocks(Ap @ Ap.T); del Ap
        for nm, K in (("lin", Klin), ("out", Kout), ("a", Ka), ("in", Kin)): np.save(f"{OUT}/gram/{mi:03d}_{nm}.npy", K.cpu().numpy())
        if mi % 14 == 0:
            d = Klin.diagonal(); c = Klin / (d[:, None] * d[None, :]).sqrt(); off = c[~torch.eye(N, dtype=bool, device="cuda")].mean().item()
            co = Kout / (Kout.diagonal()[:, None] * Kout.diagonal()[None, :]).sqrt()
            log(f"gram {mi:3d} {n:28s} |dW|^2 mean {d.mean().item():.4g} | cos lin {off:.4f} out {co[~torch.eye(N, dtype=bool, device='cuda')].mean().item():.4f}"
                f" | check Kout_ii/Klin_ii^2 {(Kout.diagonal() / d ** 2).mean().item():.3f}")
        del A, B, Klin, Kout, Kin; torch.cuda.empty_cache()
    log("gram done")


def stage_spectrum():
    """Singular values of every LoRA's update in every module (16 numbers each): the shape of the update with all
    directions thrown away. -> spectrum.npy [N, modules, r], largest first."""
    ads = load_all(); sv = np.zeros((N, len(names), RANK), np.float32)
    for mi, n in enumerate(names):
        A, B = factors(ads, n); A, B = A.double(), B.double()
        Sa = torch.bmm(A, A.transpose(1, 2)); Sb = torch.bmm(B.transpose(1, 2), B); Ma = psd_sqrt(Sa)
        ev = torch.linalg.eigvalsh(torch.bmm(Ma.transpose(1, 2), torch.bmm(Sb, Ma)))                # eigenvalues of dW^T dW
        sv[:, mi] = ev.clamp_min(0).sqrt().flip(1).float().cpu().numpy()
    np.save(f"{OUT}/spectrum.npy", sv); log("spectrum done; mean share of the top singular value in |dW|^2 by step:",
        {s: round(float((sv[np.array([x[0] for x in INDEX]) == s][:, :, 0] ** 2 / (sv[np.array([x[0] for x in INDEX]) == s] ** 2).sum(2)).mean()), 4) for s in STEPS})


if __name__ == "__main__":
    for st in STAGES: {"labels": stage_labels, "gram": stage_gram, "spectrum": stage_spectrum}[st]()
    log("STAGES DONE", STAGES)
