"""Turn the predictors of predictor_fit.py into weight-space directions and test them by patching the shared update G.

G at s steps = plain mean of (alpha / r) B_i A_i over the LoRAs trained for s steps (dense, added to the base weights at
scale 1, as in eval_g.py). Eval = eval_g.py's: 2,000 validation questions, fp32, greedy, plus the teacher-forced loss.

Stages (python predictor_patch.py OUT stage ...):
  build    the five G's; and for each step-count predictor P (output-side quadratic, f(dW) = sum_m <M_m, dW dW^T / |dW|^2>)
           its matrix M_m per module, written out from the dual weights:  M_m = sum_i alpha_i dW_i dW_i^T / |dW_i|^2.
           Eigenvectors of M_m with positive eigenvalue are output directions whose share GROWS with the target (more
           steps), negative ones are directions whose share shrinks. Kept: the top 64 of each sign, the top 64 left
           singular vectors of the matching G difference, and overlap statistics.          -> cache/*.pt, matrix.json
  base     base model and the five G's (must reproduce 54.9 / 59.6 / 74.2 / 77.8 / 81.3 / 83.2)
  outdir   move G_s toward G_t only inside a k-dimensional output subspace per module (and the reverse: take that
           subspace's change out of G_t). Subspaces: the predictor's top-k growing directions, its top-k shrinking
           directions, the top-k singular directions of G_t - G_s itself, and a random k-dim subspace.
  readout  the top growing / shrinking directions of the last layers' o_proj and down_proj read through the unembedding
  parts    each G split into its part inside / outside the predictor's growing or shrinking directions
  fewshot  the same predictor fitted on only n = 1, 2, 8, 32 LoRAs per class: is its top direction already the right one
  fmt      loss of the reply opening "The answer is" for the G's and their growing / shrinking parts (format vs function)
  skill    (after the labels) the output-side SKILL predictor within 3-step and within 6-step LoRAs, opened and patched
           like the step predictor: its 'good' and 'bad' output directions, their overlap with growing / shrinking
  dose     (after predictor_fit.py B) the per-module dose weights of the skill predictor, applied to G and to single LoRAs
Predictors: all = log2(steps) on every LoRA; 3v6, 3v50, 25v50 = -1 / +1 on two step counts.
"""
import os, sys, json, re, time
import numpy as np, torch
from concurrent.futures import ThreadPoolExecutor
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers; transformers.logging.set_verbosity_error()

OUT = sys.argv[1]; STAGES = sys.argv[2:]
DATA = os.environ.get("ARITH_DATA", "/content/arith_sft"); ROOT = os.environ.get("ADAPTERS", "/content/hfdl")
MID = "Qwen/Qwen2.5-0.5B-Instruct"; CACHE = f"{OUT}/cache"; os.makedirs(CACHE, exist_ok=True)
meta = json.load(open(f"{OUT}/index.json")); INDEX = [tuple(x) for x in meta["index"]]; names = meta["names"]; SCALE = meta["scale"]; RANK = meta["r"]
N = len(INDEX); M = len(names); steps = np.array([s for s, k in INDEX]); seeds = np.array([k for s, k in INDEX]); STEPS = [3, 6, 12, 25, 50]
mtype = np.array([n.split(".")[-1].replace("_proj", "") for n in names]); mlayer = np.array([int(n.split(".")[1]) for n in names])
PREDS = {"all": None, "3v6": (3, 6), "3v50": (3, 50), "25v50": (25, 50)}
KTOP = 64
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
T0 = time.time(); logf = open(f"{OUT}/patch_log.txt", "a")
def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
def adir(s, k):
    d = {3: "steps03", 6: "steps06", 12: "steps12", 25: "steps25"}.get(s) or ("many190" if k < 190 else "steps50_extra")
    return f"{ROOT}/{d}/lora_{k:02d}"
KA = lambda n: f"base_model.model.model.{n}.lora_A.weight"
KB = lambda n: f"base_model.model.model.{n}.lora_B.weight"

# ------------------------------------------------------------------ build: G's, predictor matrices, directions
def dual_weights():
    """Dual weights of the output-quadratic step predictors, trained on all rows they apply to (kernel ridge, centred)."""
    Kn = np.zeros((N, N)); D = np.zeros((M, N))
    for mi in range(M):
        d = np.diagonal(np.load(f"{OUT}/gram/{mi:03d}_lin.npy")); D[mi] = d
        Kn += np.load(f"{OUT}/gram/{mi:03d}_out.npy") / (d[:, None] * d[None, :])
    al = {}
    for p, pair in PREDS.items():
        idx = np.arange(N) if pair is None else np.where((steps == pair[0]) | (steps == pair[1]))[0]
        y = np.log2(steps[idx]).astype(float) if pair is None else np.where(steps[idx] == pair[1], 1.0, -1.0)
        K = Kn[np.ix_(idx, idx)]; n = len(idx); H = np.eye(n) - 1.0 / n; Kc = H @ K @ H
        a = np.linalg.solve(Kc + 1e-2 * np.trace(Kc) / n * np.eye(n), y - y.mean()); a = H @ a
        fit = Kc @ a; full = np.zeros(N); full[idx] = a; al[p] = full
        log(f"predictor {p}: n {n}, in-sample corr {np.corrcoef(fit, y)[0, 1]:.4f}")
    return al, D

def stage_build():
    al, D = dual_weights()
    with ThreadPoolExecutor(16) as ex: ads = list(ex.map(lambda sk: load_file(f"{adir(*sk)}/adapter_model.safetensors"), INDEX))
    log(f"{N} adapters in memory")
    Gs = {s: {} for s in STEPS}; DIR = {p: {} for p in PREDS}; stat = {p: [] for p in PREDS}
    for mi, n in enumerate(names):
        A = torch.stack([ad[KA(n)] for ad in ads]).cuda().float(); B = torch.stack([ad[KB(n)] for ad in ads]).cuda().float() * SCALE
        out_d = B.shape[1]
        for s in STEPS:
            j = torch.as_tensor(np.where(steps == s)[0], device="cuda")
            Gs[s][n] = ((B[j].permute(1, 0, 2).reshape(out_d, -1) @ A[j].reshape(len(j) * RANK, -1)) / len(j)).cpu()
        Sa = torch.bmm(A.double(), A.double().transpose(1, 2)); w, V = torch.linalg.eigh(Sa)
        Bp = torch.bmm(B.double(), V * w.clamp_min(0).sqrt()[:, None, :]).permute(1, 0, 2).reshape(out_d, N * RANK)    # dW_i dW_i^T = Bp_i Bp_i^T
        d = torch.as_tensor(D[mi], device="cuda")
        S = {s: None for s in STEPS}                                                          # class second moments (unit-size LoRAs)
        for s in STEPS:
            wgt = torch.as_tensor((steps == s) / (steps == s).sum(), device="cuda") / d
            S[s] = (Bp * wgt.repeat_interleave(RANK)[None, :]) @ Bp.T
        for p, pair in PREDS.items():
            wgt = torch.as_tensor(al[p], device="cuda") / d
            Mm = (Bp * wgt.repeat_interleave(RANK)[None, :]) @ Bp.T; Mm = 0.5 * (Mm + Mm.T)
            ev, U = torch.linalg.eigh(Mm.float() if out_d > 2000 else Mm); ev, U = ev.double(), U.double()
            k = min(KTOP, out_d // 2)
            Up = U[:, -k:].flip(1); Un = U[:, :k]; lp = ev[-k:].flip(0); ln = ev[:k]
            a, b = pair or (3, 50)
            Dl = (Gs[b][n] - Gs[a][n]).cuda().double(); Us, sv, _ = torch.linalg.svd(Dl, full_matrices=False); Us = Us[:, :k]
            Ds = S[b] - S[a]
            st = {"fro": float(Mm.norm()), "trace": float(ev.sum()), "pos_share": float((ev.clamp_min(0) ** 2).sum() / (ev ** 2).sum()),
                  "lam_pos": lp[:8].tolist(), "lam_neg": ln[:8].tolist(),
                  "cos_secmom_diff": float((Mm * Ds).sum() / (Mm.norm() * Ds.norm())),
                  "diff_energy": float((Dl ** 2).sum()), "sv": sv[:8].tolist()}
            for kk in (1, 4, 16, 64):
                if kk > k: continue
                st[f"e_pos{kk}"] = float(((Up[:, :kk].T @ Dl) ** 2).sum() / (Dl ** 2).sum())
                st[f"e_neg{kk}"] = float(((Un[:, :kk].T @ Dl) ** 2).sum() / (Dl ** 2).sum())
                st[f"e_svd{kk}"] = float(((Us[:, :kk].T @ Dl) ** 2).sum() / (Dl ** 2).sum())
                st[f"ov_pos_svd{kk}"] = float(((Up[:, :kk].T @ Us[:, :kk]) ** 2).sum() / kk)
                st[f"ov_neg_svd{kk}"] = float(((Un[:, :kk].T @ Us[:, :kk]) ** 2).sum() / kk)
                for nm, Uq in (("pos", Up), ("neg", Un)):                                     # share of each G's energy inside the subspace
                    st[f"g{a}_{nm}{kk}"] = float(((Uq[:, :kk].T @ Gs[a][n].cuda().double()) ** 2).sum() / (Gs[a][n].double() ** 2).sum())
                    st[f"g{b}_{nm}{kk}"] = float(((Uq[:, :kk].T @ Gs[b][n].cuda().double()) ** 2).sum() / (Gs[b][n].double() ** 2).sum())
            stat[p].append(st); DIR[p][n] = {"pos": Up.float().cpu(), "neg": Un.float().cpu(), "svd": Us.float().cpu()}
        if mi % 14 == 0:
            st = stat["all"][-1]
            log(f"build {mi:3d} {n:28s} pos share {st['pos_share']:.3f} cos(M, S50-S3) {st['cos_secmom_diff']:.3f} | energy of G50-G3 in top16: growing {st.get('e_pos16', 0):.3f} shrinking {st.get('e_neg16', 0):.3f} svd {st.get('e_svd16', 0):.3f} | overlap pos-svd {st.get('ov_pos_svd16', 0):.3f}")
        del A, B, Bp, S; torch.cuda.empty_cache()
    for s in STEPS: torch.save(Gs[s], f"{CACHE}/G{s}.pt")
    for p in PREDS: torch.save(DIR[p], f"{CACHE}/dir_{p}.pt")
    json.dump({"names": names, "stat": stat}, open(f"{OUT}/matrix.json", "w")); log("build done")

# ------------------------------------------------------------------ model and eval
tok = model = None
def setup_model():
    global tok, model, val, grp, W0, gb, tb, fb, FMT
    tok = AutoTokenizer.from_pretrained(MID); model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).cuda().eval()
    val = [json.loads(l) for l in open(f"{DATA}/val.jsonl")]
    grp = np.array([{"+": "add", "*": "mul", "/": "div"}.get(r["op"]) or ("sub_neg" if r["ans"] < 0 else "sub_pos") for r in val])
    Tk = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    P = [Tk(f"<|im_start|>user\n{r['messages'][0]['content']}<|im_end|>\n<|im_start|>assistant\nThe answer is ") for r in val]; A = [Tk(f"{r['ans']}.") for r in val]
    gb = []; tb = []
    for i in range(0, len(P), 1000):
        ch = P[i:i + 1000]; n = max(len(e) for e in ch)
        ids = torch.full((len(ch), n), tok.pad_token_id); att = torch.zeros((len(ch), n), dtype=torch.long)
        for b, e in enumerate(ch): ids[b, n - len(e):] = torch.tensor(e); att[b, n - len(e):] = 1
        gb.append((ids.cuda(), att.cuda()))
    for i in range(0, len(P), 500):
        p, a = P[i:i + 500], A[i:i + 500]; n = max(len(x) + len(y) for x, y in zip(p, a)); La = max(len(y) for y in a)
        ids = torch.full((len(p), n), tok.pad_token_id); att = torch.zeros((len(p), n), dtype=torch.long); m = torch.zeros((len(p), La), dtype=torch.bool)
        for b, (x, y) in enumerate(zip(p, a)):
            s = x + y; ids[b, n - len(s):] = torch.tensor(s); att[b, n - len(s):] = 1; m[b, La - len(y):] = True
        tb.append((ids.cuda(), att.cuda(), m.cuda(), La))
    # the reply format: the tokens of "The answer is" right after the assistant header (given as a prefill in every eval)
    FMT = Tk("The answer is"); H = [Tk(f"<|im_start|>user\n{r['messages'][0]['content']}<|im_end|>\n<|im_start|>assistant\n") + FMT for r in val]; fb = []
    for i in range(0, len(H), 1000):
        ch = H[i:i + 1000]; n = max(len(e) for e in ch)
        ids = torch.full((len(ch), n), tok.pad_token_id); att = torch.zeros((len(ch), n), dtype=torch.long)
        for b, e in enumerate(ch): ids[b, n - len(e):] = torch.tensor(e); att[b, n - len(e):] = 1
        fb.append((ids.cuda(), att.cuda()))
    W0 = {n: mod(n).weight.detach().clone() for n in names}
def fmt_loss():
    """Mean loss of each token of "The answer is" as the start of the reply (the format the LoRAs were also trained on)."""
    L = len(FMT); tot = torch.zeros(L, device="cuda"); cnt = 0
    for ids, att in fb:
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, -L - 1:-1]
        lp = torch.log_softmax(model.lm_head(h).float(), -1).gather(2, ids[:, -L:][..., None])[..., 0]; tot -= lp.sum(0); cnt += ids.shape[0]
    return (tot / cnt).tolist()
def mod(n):
    m = model.model
    for p in n.split("."): m = getattr(m, p)
    return m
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
def tf_loss():
    Ls = []
    for ids, att, m, La in tb:
        h = model.model(input_ids=ids, attention_mask=att).last_hidden_state[:, -La - 1:-1]
        lp = torch.log_softmax(model.lm_head(h).float(), -1).gather(2, ids[:, -La:][..., None])[..., 0]
        Ls.append(-(lp * m).sum(1))
    return torch.cat(Ls).cpu().numpy()
GR = ["add", "sub_pos", "sub_neg", "mul", "div"]
done = set(); fout = None
def ev(key, fn, extra=None):
    """Score the model W0 + fn(name) (fn may return None for 'no change'); one line in patch_results.jsonl."""
    global fout
    if fout is None:
        if os.path.exists(f"{OUT}/patch_results.jsonl"): done.update(json.loads(l)["key"] for l in open(f"{OUT}/patch_results.jsonl"))
        fout = open(f"{OUT}/patch_results.jsonl", "a")
    if key in done: return
    for n in names:
        d = fn(n) if fn is not None else None
        mod(n).weight.copy_(W0[n] if d is None else W0[n] + d.cuda())
    ok = greedy(); ls = tf_loss(); fl = fmt_loss()
    r = {"key": key, "acc": float(ok.mean()), "loss": float(ls.mean()), "fmt": fl, "bits": np.packbits(ok).tobytes().hex()}
    for g in GR: r[f"acc_{g}"] = float(ok[grp == g].mean()); r[f"loss_{g}"] = float(ls[grp == g].mean())
    if extra: r.update(extra)
    fout.write(json.dumps(r) + "\n"); fout.flush(); done.add(key)
    log(f"{key:44s} acc {r['acc']:.4f} loss {r['loss']:.4f} | sub+ {r['acc_sub_pos']:.3f} sub- {r['acc_sub_neg']:.3f} mul {r['acc_mul']:.3f} | format loss {' '.join(f'{x:.3f}' for x in fl)}")

_G = {}
def G(s):
    if s not in _G: _G[s] = {n: v.cuda() for n, v in torch.load(f"{CACHE}/G{s}.pt").items()}
    return _G[s]

def stage_base():
    ev("base", None)
    for s in STEPS: ev(f"G{s}", lambda n: G(s)[n], {"steps": s})

def stage_outdir():
    gen = torch.Generator().manual_seed(0); RND = {}
    for n in names:
        o = G(3)[n].shape[0]; RND[n] = torch.linalg.qr(torch.randn(o, min(KTOP, o // 2), generator=gen))[0].cuda()
    for p, (a, b) in (("3v50", (3, 50)), ("all", (3, 50)), ("3v6", (3, 6)), ("25v50", (25, 50))):
        DIR = torch.load(f"{CACHE}/dir_{p}.pt")
        U = lambda n, kind: RND[n] if kind == "rand" else (torch.cat([DIR[n]["pos"].cuda(), DIR[n]["neg"].cuda()], 1) if kind == "both" else DIR[n][kind].cuda())
        for k in (1, 4, 16, 64):
            for kind in ("pos", "neg", "svd", "rand"):
                def sub(n, kind=kind, k=k):
                    u = U(n, kind)[:, :k]; return u @ (u.T @ (G(b)[n] - G(a)[n]))
                en = sum(float((sub(n) ** 2).sum()) for n in names) / sum(float(((G(b)[n] - G(a)[n]) ** 2).sum()) for n in names)
                ex = {"pred": p, "a": a, "b": b, "k": k, "kind": kind, "energy": en}
                ev(f"outdir|{p}|G{a}+{kind}{k}", lambda n: G(a)[n] + sub(n), dict(ex, op="add"))
                ev(f"outdir|{p}|G{b}-{kind}{k}", lambda n: G(b)[n] - sub(n), dict(ex, op="remove"))

def stage_parts():
    """Each G split by the predictor's subspaces: only its part inside the growing-k (or shrinking-k) output directions,
    and G with that part taken out. Says which part of a G does the work."""
    for p, (a, b) in (("3v50", (3, 50)), ("3v6", (3, 6))):
        DIR = torch.load(f"{CACHE}/dir_{p}.pt")
        for s_ in (a, b):
            for k in (1, 4, 16):
                for kind in ("pos", "neg", "svd"):
                    def part(n, kind=kind, k=k):
                        u = DIR[n][kind].cuda()[:, :k]; return u @ (u.T @ G(s_)[n])
                    en = sum(float((part(n) ** 2).sum()) for n in names) / sum(float((G(s_)[n] ** 2).sum()) for n in names)
                    ex = {"pred": p, "steps": s_, "k": k, "kind": kind, "energy": en}
                    ev(f"parts|{p}|G{s_}|only_{kind}{k}", part, dict(ex, op="only"))
                    ev(f"parts|{p}|G{s_}|without_{kind}{k}", lambda n: G(s_)[n] - part(n), dict(ex, op="without"))

def stage_fewshot():
    """How many LoRAs the trick needs. The same output-side predictor (3 vs 50 steps) fitted on only n LoRAs per class;
    its top growing direction per module is then used exactly as in 'outdir' (G3 + [G50 - G3] inside that direction).
    Compared with the top singular direction of the difference of the two n-LoRA means (the direct estimate from the
    same LoRAs). The 3-step LoRAs are seeds 0..n-1, the 50-step ones seeds 100..100+n-1 (no shared seeds)."""
    FULL = torch.load(f"{CACHE}/dir_3v50.pt"); rows = {}
    OFFS = [int(x) for x in os.environ.get("FEW_OFF", "0").split(",")]                        # other seed choices, to see the spread (n = 1 only)
    for nn, off in [(nn, 0) for nn in (1, 2, 8, 32)] + [(1, o) for o in OFFS if o]:
        sk = [(3, off + k) for k in range(nn)] + [(50, 100 + off + k) for k in range(nn)]; y = np.array([-1.0] * nn + [1.0] * nn); n2 = 2 * nn
        ads = [load_file(f"{adir(*x)}/adapter_model.safetensors") for x in sk]
        Bps = {}; Kn = torch.zeros((n2, n2), dtype=torch.float64, device="cuda"); Usvd = {}
        for n in names:
            A = torch.stack([ad[KA(n)] for ad in ads]).cuda().double(); B = torch.stack([ad[KB(n)] for ad in ads]).cuda().double() * SCALE
            w, V = torch.linalg.eigh(torch.bmm(A, A.transpose(1, 2))); Bp = torch.bmm(B, V * w.clamp_min(0).sqrt()[:, None, :])     # [n2, out, r]
            d = (Bp ** 2).sum((1, 2)); Bp = Bp / d.sqrt()[:, None, None]                         # unit-size LoRAs: dW dW^T / |dW|^2 = Bp Bp^T
            Bf = Bp.permute(1, 0, 2).reshape(Bp.shape[1], n2 * RANK); X = Bf.T @ Bf
            Kn += (X ** 2).view(n2, RANK, n2, RANK).sum((1, 3)); Bps[n] = Bf.float().cpu()
            dW = torch.bmm(B, A); Dm = dW[nn:].mean(0) - dW[:nn].mean(0)
            if Dm.shape[0] <= Dm.shape[1]: u1 = torch.linalg.eigh(Dm @ Dm.T)[1][:, -1:]          # top left singular vector from the smaller Gram (GPU svd is slow)
            else: u1 = Dm @ torch.linalg.eigh(Dm.T @ Dm)[1][:, -1:]
            Usvd[n] = (u1 / u1.norm()).float()
        H = torch.eye(n2, dtype=torch.float64, device="cuda") - 1.0 / n2; Kc = H @ Kn @ H
        al = H @ torch.linalg.solve(Kc + 1e-2 * Kc.diagonal().mean() * torch.eye(n2, dtype=torch.float64, device="cuda"), torch.as_tensor(y, device="cuda"))
        Upred = {}; ov = {"pred": [], "svd": []}
        for n in names:
            Bf = Bps[n].cuda().double(); Q, R = torch.linalg.qr(Bf)                             # M = Bf diag(w) Bf^T = Q (R diag(w) R^T) Q^T
            S = (R * al.repeat_interleave(RANK)[None, :]) @ R.T; e, v = torch.linalg.eigh(0.5 * (S + S.T))
            Upred[n] = (Q @ v[:, -1:]).float()
            f = FULL[n]["pos"][:, :1].cuda()
            ov["pred"].append(float((Upred[n].T @ f) ** 2)); ov["svd"].append(float((Usvd[n].T @ f) ** 2))
        for src, U in (("pred", Upred), ("svd", Usvd)):
            def sub(n): return U[n] @ (U[n].T @ (G(50)[n] - G(3)[n]))
            en = sum(float((sub(n) ** 2).sum()) for n in names) / sum(float(((G(50)[n] - G(3)[n]) ** 2).sum()) for n in names)
            ev(f"fewshot|n={nn}|{src}|G3+dir1" + (f"|off={off}" if off else ""), lambda n: G(3)[n] + sub(n),
               {"n": nn, "src": src, "off": off, "energy": en, "overlap_full_growing": float(np.mean(ov[src]))})
        del ads, Bps; torch.cuda.empty_cache()

def stage_fmt():
    """Format versus function: loss of the reply opening "The answer is" (never needed in the evals, where it is prefilled)
    next to accuracy, for the base model, the G's, and each G with its part inside the predictor's growing or shrinking
    output directions kept alone or taken out."""
    ev("fmt|base", None)
    for s in STEPS: ev(f"fmt|G{s}", lambda n: G(s)[n], {"steps": s})
    DIR = torch.load(f"{CACHE}/dir_3v50.pt")
    for s_ in (3, 50):
        for k in (1, 4, 16):
            for kind in ("neg", "pos"):
                def part(n, kind=kind, k=k):
                    u = DIR[n][kind].cuda()[:, :k]; return u @ (u.T @ G(s_)[n])
                ex = {"pred": "3v50", "steps": s_, "k": k, "kind": kind}
                ev(f"fmt|G{s_}|only_{kind}{k}", part, dict(ex, op="only"))
                ev(f"fmt|G{s_}|without_{kind}{k}", lambda n: G(s_)[n] - part(n), dict(ex, op="without"))

def stage_readout():
    Wu = model.lm_head.weight.float(); gam = model.model.norm.weight.float(); allres = {}
    for p in ("3v50", "3v6", "all"):
        DIR = torch.load(f"{CACHE}/dir_{p}.pt"); res = {}
        for n in names:
            l = int(n.split(".")[1])
            if l < 16 or not (n.endswith("o_proj") or n.endswith("down_proj")): continue
            res[n] = {}
            for kind in ("pos", "neg"):
                for c in range(3):
                    lg = Wu @ (gam * DIR[n][kind][:, c].cuda()); top = lg.topk(8).indices.tolist(); bot = (-lg).topk(8).indices.tolist()
                    res[n][f"{kind}{c}"] = {"top": [tok.decode([t]) for t in top], "bottom": [tok.decode([t]) for t in bot]}
            if p == "3v50" and l >= 20: log(p, n, {k: v["top"][:6] + ["|"] + v["bottom"][:6] for k, v in res[n].items() if k.endswith("0")})
        allres[p] = res
    json.dump(allres, open(f"{OUT}/readout.json", "w"))

def stage_dose():
    """The per-module dose weights of the skill predictor, tested by changing the dose.
    dose[i, m] = <dW_i, g> / |g|^2 for module m (g = shared update of the LoRA's own step count, without LoRA i's seed):
    1 on average, and it differs between LoRAs. A ridge regression predicts a LoRA's loss (within its step count) from
    its 168 doses. If the weights are causal, adding d_m * g_m to module m (which raises that dose by exactly d_m) should
    change the loss by sum_m b_m d_m. Tested on G itself and on single LoRAs, along the predicted steepest descent,
    the opposite direction, and with the same d_m shuffled across modules of the same type."""
    dose = np.load(f"{OUT}/dose.npy"); loss = np.load(f"{OUT}/loss.npy").astype(np.float64)
    cls = np.searchsorted(STEPS, steps); X = dose[np.arange(N)[:, None], np.arange(M)[None, :], cls[:, None]]        # [N, M] own dose
    tg = {"loss": loss.mean(1)}
    for g in GR: tg[f"loss_{g}"] = loss[:, grp == g].mean(1)
    def zs(V):
        Z = np.array(V, dtype=float); sd = {}
        for s_ in STEPS:
            m = steps == s_; sd[s_] = V[m].std(0); Z[m] = (V[m] - V[m].mean(0)) / (sd[s_] + 1e-12)
        return Z, sd
    Xz, sdx = zs(X); fold = seeds % 5; res = {}; rng = np.random.default_rng(0)
    for tn in os.environ.get("DOSE_TARGETS", "loss").split(","):
        yz, sdy = zs(tg[tn]); best = None
        for lam in 10.0 ** np.arange(0, 5.01, 0.5):
            p = np.zeros(N)
            for f in range(5):
                tr = fold != f; p[~tr] = Xz[~tr] @ np.linalg.solve(Xz[tr].T @ Xz[tr] + lam * np.eye(M), Xz[tr].T @ yz[tr])
            r2 = 1 - ((yz - p) ** 2).sum() / (yz ** 2).sum()
            if best is None or r2 > best[0]: best = (r2, lam)
        w = np.linalg.solve(Xz.T @ Xz + best[1] * np.eye(M), Xz.T @ yz)
        res[tn] = {"cv_r2": float(best[0]), "lam": float(best[1]), "w": w.tolist()}
        log(f"dose ridge for {tn}: held-out R2 {best[0]:.4f} (lambda {best[1]:g}); weight by type " +
            " ".join(f"{ty}:{w[mtype == ty].sum():+.3f}" for ty in ["q", "k", "v", "o", "gate", "up", "down"]))
        for s_ in [int(x) for x in os.environ.get("DOSE_STEPS", "3,6,50").split(",")]:
            b = w * sdy[s_] / sdx[s_]; res[tn][f"b{s_}"] = b.tolist()                         # change of loss per unit of dose in module m
            for eta in (0.1, 0.2, 0.4):
                d = -eta * np.sqrt(M) * b / np.linalg.norm(b); variants = {"down": d, "up": -d}
                for c in range(2):
                    dp = d.copy()
                    for ty in set(mtype): ix = np.where(mtype == ty)[0]; dp[ix] = d[rng.permutation(ix)]
                    variants[f"shuf{c}"] = dp
                for vn, dv in variants.items():
                    dd = dict(zip(names, dv.tolist())); ex = {"target": tn, "steps": s_, "eta": eta, "variant": vn, "pred_dloss": float(b @ dv)}
                    ev(f"dose|{tn}|G{s_}|{vn}|eta={eta}", lambda n: G(s_)[n] * (1 + dd[n]), dict(ex, on="G"))
                    if eta != 0.2: continue
                    for k in range(4):
                        ad = load_file(f"{adir(s_, k)}/adapter_model.safetensors")
                        lw = lambda n: SCALE * (ad[KB(n)].cuda() @ ad[KA(n)].cuda())
                        if vn == "down": ev(f"dose|lora{k}|steps{s_}", lw, {"steps": s_, "seed": k, "on": "lora", "variant": "none"})
                        ev(f"dose|{tn}|lora{k}|steps{s_}|{vn}|eta={eta}", lambda n: lw(n) + dd[n] * G(s_)[n], dict(ex, on="lora", seed=k))
    json.dump(res, open(f"{OUT}/dose_fit.json", "w"))

def stage_skill():
    """Open the SKILL predictor the same way as the step predictor. Among the LoRAs of one step count s, an output-side
    quadratic predictor of how well a LoRA does (target: minus its z-scored loss; ridge strength by 5 folds of seeds).
    Its matrix per module, M_m = sum_i alpha_i dW_i dW_i^T / |dW_i|^2: positive eigenvectors = output directions whose
    share goes with LOWER loss ('good'), negative = with higher loss ('bad'). Compared with the step predictor's growing
    and shrinking directions (pair s -> next step count), then patched: G_s moved to a later G inside those directions."""
    loss = np.load(f"{OUT}/loss.npy").astype(np.float64).mean(1); res = {}
    Kn = np.zeros((N, N)); D = np.zeros((M, N))
    def ld(mi):
        d = np.diagonal(np.load(f"{OUT}/gram/{mi:03d}_lin.npy")).copy(); return mi, d, np.load(f"{OUT}/gram/{mi:03d}_out.npy") / (d[:, None] * d[None, :])
    with ThreadPoolExecutor(8) as ex:
        for mi, d, K in ex.map(ld, range(M)): D[mi] = d; Kn += K
    log("skill: kernels loaded")
    for s_, nxt, pname in ((3, 6, "3v6"), (6, 12, None)):
        idx = np.where(steps == s_)[0]; n = len(idx); y = -(loss[idx] - loss[idx].mean()) / loss[idx].std(); fo = seeds[idx] % 5; K = Kn[np.ix_(idx, idx)]
        def fit(tr, lam):
            H = np.eye(len(tr)) - 1.0 / len(tr); Kc = H @ K[np.ix_(tr, tr)] @ H
            return H @ np.linalg.solve(Kc + lam * np.trace(Kc) / len(tr) * np.eye(len(tr)), y[tr] - y[tr].mean())
        best = None
        for lam in 10.0 ** np.arange(-4, 1.01, 0.5):
            p = np.zeros(n)
            for f in range(5):
                tr = np.where(fo != f)[0]; te = np.where(fo == f)[0]; a = fit(tr, lam)
                p[te] = (K[np.ix_(te, tr)] - K[np.ix_(tr, tr)].mean(0)[None, :]) @ a + y[tr].mean()
            r2 = 1 - ((y - p) ** 2).sum() / (y ** 2).sum()
            if best is None or r2 > best[0]: best = (r2, lam)
        al = fit(np.arange(n), best[1]); log(f"skill predictor at {s_} steps: n {n}, held-out R2 {best[0]:.3f} at lambda {best[1]:g}")
        with ThreadPoolExecutor(16) as ex: ads = list(ex.map(lambda i: load_file(f"{adir(*INDEX[i])}/adapter_model.safetensors"), idx))
        DIRs = torch.load(f"{CACHE}/dir_{pname}.pt") if pname else None; U = {}; st = []
        for mi, nm in enumerate(names):
            A = torch.stack([ad[KA(nm)] for ad in ads]).cuda().double(); B = torch.stack([ad[KB(nm)] for ad in ads]).cuda().double() * SCALE; out_d = B.shape[1]
            w, V = torch.linalg.eigh(torch.bmm(A, A.transpose(1, 2)))
            Bp = torch.bmm(B, V * w.clamp_min(0).sqrt()[:, None, :]).permute(1, 0, 2).reshape(out_d, n * RANK)
            wgt = torch.as_tensor(al / D[mi][idx], device="cuda")
            Mm = (Bp * wgt.repeat_interleave(RANK)[None, :]) @ Bp.T; Mm = 0.5 * (Mm + Mm.T)
            e, Uu = torch.linalg.eigh(Mm.float() if out_d > 2000 else Mm); Uu = Uu.float()
            U[nm] = {"good": Uu[:, -16:].flip(1).cpu(), "bad": Uu[:, :16].cpu()}
            r = {"fro": float(Mm.norm()), "pos_share": float((e.clamp_min(0) ** 2).sum() / (e ** 2).sum())}
            Dl = (G(nxt)[nm] - G(s_)[nm])
            for kk in (1, 4, 16):
                for kind in ("good", "bad"):
                    u = U[nm][kind][:, :kk].cuda()
                    r[f"e_{kind}{kk}"] = float(((u.T @ Dl) ** 2).sum() / (Dl ** 2).sum())
                    r[f"g_{kind}{kk}"] = float(((u.T @ G(s_)[nm]) ** 2).sum() / (G(s_)[nm] ** 2).sum())
                    if DIRs is not None:
                        for sk in ("pos", "neg"): r[f"ov_{kind}_{sk}{kk}"] = float(((u.T @ DIRs[nm][sk][:, :kk].cuda()) ** 2).sum() / kk)
            st.append(r); del A, B, Bp, Mm, Uu
        torch.save(U, f"{CACHE}/dir_skill{s_}.pt"); mean = lambda k: float(np.mean([x[k] for x in st if k in x]))
        res[str(s_)] = {"cv_r2": float(best[0]), "lam": float(best[1]), "stat": st}
        log(f"skill {s_}: top good direction holds {mean('e_good1'):.3f} of G{nxt}-G{s_} and {mean('g_good1'):.3f} of G{s_}; top bad {mean('e_bad1'):.3f} / {mean('g_bad1'):.3f}"
            + (f" | overlap good-growing {mean('ov_good_pos1'):.3f} good-shrinking {mean('ov_good_neg1'):.3f} bad-growing {mean('ov_bad_pos1'):.3f} bad-shrinking {mean('ov_bad_neg1'):.3f}" if DIRs is not None else ""))
        json.dump(res, open(f"{OUT}/skill_matrix.json", "w"))
        for b in ((6, 50) if s_ == 3 else (12,)):
            for kk in (1, 4, 16):
                for kind in ("good", "bad"):
                    def sub(nm, kind=kind, kk=kk):
                        u = U[nm][kind][:, :kk].cuda(); return u @ (u.T @ (G(b)[nm] - G(s_)[nm]))
                    en = sum(float((sub(nm) ** 2).sum()) for nm in names) / sum(float(((G(b)[nm] - G(s_)[nm]) ** 2).sum()) for nm in names)
                    ex = {"skill_steps": s_, "a": s_, "b": b, "k": kk, "kind": kind, "energy": en}
                    ev(f"skill|{s_}|G{s_}+{kind}{kk}->G{b}", lambda nm: G(s_)[nm] + sub(nm), dict(ex, op="add"))
                    ev(f"skill|{s_}|G{b}-{kind}{kk}", lambda nm: G(b)[nm] - sub(nm), dict(ex, op="remove"))
        del ads

if __name__ == "__main__":
    if "build" in STAGES: stage_build()
    rest = [s for s in STAGES if s != "build"]
    if rest:
        setup_model()
        for st in rest: {"base": stage_base, "outdir": stage_outdir, "readout": stage_readout, "dose": stage_dose, "parts": stage_parts, "fewshot": stage_fewshot, "fmt": stage_fmt, "skill": stage_skill}[st]()
    log("STAGES DONE", STAGES)
