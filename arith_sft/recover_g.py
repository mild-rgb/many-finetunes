"""How many LoRAs does it take to recover the shared update G, and does a quadratic classifier get there faster than the mean?

Picture from classify_quadratic.py: every LoRA is one shared full update G read through its own random A,
    B_i ~ G A_i^T,   dW_i = B_i A_i ~ G A_i^T A_i        (G: out x in, A_i: 16 x in, random)
This script estimates G (or its top output directions) from n = 1, 2, 4, ..., 128 LoRAs in several ways and scores every
estimate on LoRAs it never saw. Torch, runs on one GPU.

Split of the 190 LoRAs (fixed permutation, seed 0): 128 "pool" LoRAs to estimate from, 16 "val" LoRAs used only to pick
one ridge strength and one rescale factor per module, 46 "test" LoRAs. For each n the estimate is repeated on up to 4
disjoint chunks of the pool ("draws").

Estimators, per module, from the n LoRAs (As = their A's stacked [n r, in], Bs = their B's stacked [out, n r]):
  mean    : M = mean_i B_i A_i. Since mean_i A_i^T A_i ~ (r / 3 in) I for PEFT's init, G_hat = c M. Three choices of c:
            mean_th  c = 3 in / r (the unbiased one), mean_fit  c that best predicts the val LoRAs' B,
            mean_nm  c that gives the predicted B of the val LoRAs the norm of their real B.
  window  : ridge fit of B_i = G A_i^T, G_hat = Bs (As As^T + lam)^-1 As, lam picked on val. (lam -> infinity is the mean.)
  second  : pooled output second moment sum_i dW_i dW_i^T / |dW_i dW_i^T|. Output directions only.
  clf1    : the quadratic classifier of classify_quadratic.py (features dW dW^T, dual logistic regression over all modules
            at once), trained on the n LoRAs against n spectrum-matched noise samples. Its matrix W_m is symmetric
            out x out, so it also gives output directions only.
  clfN    : the same classifier trained on the n LoRAs against all 512 noise samples ("enough noise").
  mean_X{k} : the mean projected on the top-k output directions of X (own = the mean itself, second, clf1, clfN), then
            rescaled on val. This is the only way a classifier matrix can be turned into a G estimate: it has no input side.

Scores:
  output directions (top k = 1, 4, 16 of each estimator):
      ov_mean / ov_sec : overlap |U_k^T R_k|^2 / k with reference directions R taken from the 62 val + test LoRAs
                         (top left singular vectors of their mean update / top eigenvectors of their second moment)
      en               : share of a test LoRA's energy |dW_j|^2 that lies inside the k directions (needs no reference)
  G itself: predict B_j of every test LoRA from its A_j alone, B_hat = G_hat A_j^T. r2 (at the estimator's own scale) and
      cos (cos^2 = r2 at the best possible rescale).
  task accuracy (--eval): the model with dW = (G_hat A^T) A for a fresh random A that no training run used, on val.jsonl
      (fp32, greedy, 10 new tokens, first integer = answer, same protocol as always_on/gpu_causal.py).

Usage: python recover_g.py ADAPTER_DIR OUT [--quick] [--eval --val=VAL.jsonl [--nq=2000]] [--eval-only]
  --quick: layers 0 and 23 only (smoke test).  Writes OUT/{log.txt, results.json, clf.json, fresh_B.pt, evals.json}.
"""
import os, sys, json, re, math, time
import numpy as np, torch
from safetensors.torch import load_file

D, OUT = sys.argv[1], sys.argv[2]
QUICK, DO_EVAL, EVAL_ONLY = "--quick" in sys.argv, "--eval" in sys.argv or "--eval-only" in sys.argv, "--eval-only" in sys.argv
opt = lambda k, d: next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)
NQ, VALPATH = int(opt("nq", 2000)), opt("val", None)
os.makedirs(OUT, exist_ok=True)
dev, F64 = "cuda", torch.float64
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
torch.manual_seed(0)
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
T0 = time.time()
mins = lambda: f"{(time.time() - T0) / 60:.1f} min"

cfg = json.load(open(f"{D}/lora_00/adapter_config.json")); SCALE = cfg["lora_alpha"] / cfg["r"]; RK = cfg["r"]
N, NP, NV, NZ, KD = 190, 128, 16, 512, 16
ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
ad0 = load_file(f"{D}/lora_00/adapter_model.safetensors")
NL = 1 + max(int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in ad0)
mods = [f"model.layers.{L}.{t}" for L in range(NL) for t in ORDER if not QUICK or L in (0, NL - 1)]
NM = len(mods)
perm = np.random.default_rng(0).permutation(N)
pool, val, test, held = perm[:NP], perm[NP:NP + NV], perm[NP + NV:], perm[NP:]
NS = [1, 2, 4, 8, 16, 32, 64, 128]
SUB = {(n, d): np.arange(d * n, (d + 1) * n) for n in NS for d in range(min(4, NP // n))}     # positions inside the pool
NZIDX = torch.arange(NZ, device=dev) % NP            # noise sample t has the singular values of pool LoRA t mod 128
NB = NP + NZ
KOV = (1, 4, 16)
RIDGES = (0.003, 0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0)
CLF_LAM = 1e-3                                       # what cross-validation picked in classify_quadratic.py
EVAL_COMBOS = [c for c in SUB if c[1] < 2]
EVAL_EST = ["mean_th", "mean_nm", "mean_fit", "window", "mean_own4", "mean_clfN4", "mean_clfN16"]
log(f"{N} LoRAs: pool {NP}, val {NV}, test {len(test)} | {NM} modules | {len(SUB)} (n, draw) subsets | scale {SCALE} rank {RK}")

stackA = lambda X: X.reshape(-1, X.shape[2])                              # [n, r, in]  -> [n r, in]
stackB = lambda X: X.permute(1, 0, 2).reshape(X.shape[1], -1)             # [n, out, r] -> [out, n r], same column order
def left_top(H, k):
    """Top-k left singular vectors of H [out, c]."""
    if H.shape[0] <= H.shape[1]:
        return torch.linalg.eigh(H @ H.T)[1][:, -k:].flip(1)
    w, e = torch.linalg.eigh(H.T @ H); w, e = w[-k:].flip(0), e[:, -k:].flip(1)
    return H @ e / w.clamp_min(1e-300).sqrt()
def lora_M(A, B):
    """M [n, out, r] with M M^T = dW dW^T, its squared singular values (largest first) and the feature norm q."""
    M = B @ torch.linalg.cholesky(A @ A.transpose(1, 2))
    s2 = torch.linalg.eigvalsh(M.transpose(1, 2) @ M).flip(-1).clamp_min(0)
    return M, s2, (s2 ** 2).sum(1).sqrt()
def noise_M(j, out, s2pool):
    """512 spectrum-matched noise samples for module j: random orthonormal 16-frames times a pool LoRA's singular values."""
    g = torch.Generator(device=dev); g.manual_seed(10_000 + j)
    X = torch.randn(NZ, out, RK, generator=g, device=dev, dtype=torch.float32).double()
    L = torch.linalg.cholesky(X.transpose(1, 2) @ X)
    F = torch.linalg.solve_triangular(L.transpose(1, 2), X, upper=True, left=False)
    return F * s2pool[NZIDX].sqrt()[:, None, :]

if not EVAL_ONLY:
    # ============================================================ load
    A_all = {m: None for m in mods}; B_all = {m: None for m in mods}
    for i in range(N):
        ad = load_file(f"{D}/lora_{i:02d}/adapter_model.safetensors")
        for m in mods:
            a, b = ad[f"base_model.model.{m}.lora_A.weight"].float(), ad[f"base_model.model.{m}.lora_B.weight"].float()
            if A_all[m] is None: A_all[m] = torch.empty(N, *a.shape); B_all[m] = torch.empty(N, *b.shape)
            A_all[m][i] = a; B_all[m][i] = b
    log(f"adapters loaded, {mins()}")

    # ============================================================ pass 1: output-side kernel over pool LoRAs + noise
    K = torch.zeros(NB, NB, dtype=F64, device=dev)
    for j, m in enumerate(mods):
        A = A_all[m][pool].to(dev, F64); B = B_all[m][pool].to(dev, F64) * SCALE
        M, s2, q = lora_M(A, B); MS = noise_M(j, B.shape[1], s2); qq = torch.cat([q, q[NZIDX]])
        Z = torch.cat([M, MS]).permute(0, 2, 1).reshape(NB * RK, -1).float()
        G = (Z @ Z.T).view(NB, RK, NB, RK)
        K += (G.double() ** 2).sum((1, 3)) / torch.outer(qq, qq) / NM
        del G, Z, M, MS
    Kn = K.cpu().numpy(); del K
    off = lambda X: float((X.sum() - np.trace(X)) / (len(X) * (len(X) - 1)))
    log(f"pass 1 done, {mins()} | mean kernel: LoRA-LoRA {off(Kn[:NP, :NP]):.4f}  noise-noise {off(Kn[NP:, NP:]):.4f}  "
        f"LoRA-noise {Kn[:NP, NP:].mean():.4f}  diag {np.diag(Kn).mean():.4f}")

    # ============================================================ classifiers (dual logistic regression, class-balanced)
    def fit(Kt, y, lam, c, iters=200):
        """min over (a, b) of sum_s c_s log(1 + exp(-y_s f_s)) + lam/2 a^T K a, f = K a + b. Direction: w = sum a_s phi_s."""
        n = len(y); a = np.zeros(n); b = 0.0
        loss = lambda a, b: float((c * np.logaddexp(0, -y * (Kt @ a + b))).sum() + 0.5 * lam * a @ Kt @ a)
        L = loss(a, b)
        for _ in range(iters):
            p = np.exp(-np.logaddexp(0, y * (Kt @ a + b))); g = -y * p * c; h = p * (1 - p) * c
            ra, rb = g + lam * a, g.sum()
            if np.abs(Kt @ ra).max() < 1e-11 and abs(rb) < 1e-11: break
            J = np.empty((n + 1, n + 1)); J[:n, :n] = h[:, None] * Kt + lam * np.eye(n); J[:n, n] = h; J[n, :n] = h @ Kt; J[n, n] = h.sum()
            dd = np.linalg.lstsq(J, -np.r_[ra, rb], rcond=None)[0]; t = 1.0
            while t > 1e-10 and loss(a + t * dd[:n], b + t * dd[n]) > L: t /= 2
            if t <= 1e-10: break
            a, b = a + t * dd[:n], b + t * dd[n]; L = loss(a, b)
        return a, b
    COEF, CLF = {}, {}
    for (n, d), pp in SUB.items():
        rest = np.setdiff1d(np.arange(NP), pp)
        for var, nz in (("clf1", pp), ("clfN", np.arange(NZ))):
            idx = np.r_[pp, NP + nz]; y = np.r_[np.ones(n), -np.ones(len(nz))]
            c = np.r_[np.full(n, 0.5 / n), np.full(len(nz), 0.5 / len(nz))]
            a, b = fit(Kn[np.ix_(idx, idx)], y, CLF_LAM, c)
            COEF[(n, d, var)] = (nz, a[:n].copy(), a[n:].copy())
            r = {"train_acc": float((((Kn[np.ix_(idx, idx)] @ a + b) > 0) == (y > 0)).mean())}
            if len(rest):                                    # pool LoRAs it was not trained on, and (clf1) their noise twins
                fp = Kn[np.ix_(rest, idx)] @ a + b; r["heldout_lora_recall"] = float((fp > 0).mean())
                if var == "clf1": r["heldout_noise_reject"] = float(((Kn[np.ix_(NP + rest, idx)] @ a + b) < 0).mean())
            r["a_pos_sum"], r["a_neg_sum"] = float(a[:n].sum()), float(a[n:].sum())
            CLF[f"{n}_{d}_{var}"] = r
    json.dump(CLF, open(f"{OUT}/clf.json", "w"), indent=1)
    for n in NS:
        g = lambda var, key: np.mean([CLF[f"{n}_{d}_{var}"].get(key, float("nan")) for d in range(min(4, NP // n))])
        log(f"  classifier n={n:3d} | clf1: unseen LoRAs called LoRA {g('clf1', 'heldout_lora_recall'):.3f}, their noise called noise "
            f"{g('clf1', 'heldout_noise_reject'):.3f} | clfN: unseen LoRAs called LoRA {g('clfN', 'heldout_lora_recall'):.3f}")
    log(f"classifiers done, {mins()}")

    # ============================================================ pass 2: estimates and scores, module by module
    def top_eig_W(Zc, coef, k, dense=False):
        """Top-k eigenvectors (largest eigenvalue first) of W = Zc diag(coef) Zc^T, Zc [out, rows]."""
        out = Zc.shape[0]
        if out <= 1024 or dense:
            return torch.linalg.eigh((Zc * coef) @ Zc.T)[1][:, -k:].flip(1)
        Zf, cf = Zc.float(), coef.float()[:, None]                        # big modules: block power iteration, then Rayleigh-Ritz
        X = torch.linalg.qr(torch.randn(out, k + 48, device=dev))[0]
        for _ in range(40): X = torch.linalg.qr(Zf @ (cf * (Zf.T @ X)))[0]
        X = X.double(); T = X.T @ ((Zc * coef) @ (Zc.T @ X))
        return X @ torch.linalg.eigh((T + T.T) / 2)[1][:, -k:].flip(1)
    R = {"N": N, "pool": pool.tolist(), "val": val.tolist(), "test": test.tolist(), "NS": NS, "quick": QUICK,
         "draws": {n: min(4, NP // n) for n in NS}, "mod": {}, "iter_check": {}}
    BP = {(e, n, d): {} for e in EVAL_EST for (n, d) in EVAL_COMBOS}; AF = {}
    fgen = torch.Generator(); fgen.manual_seed(12345)
    checked = False
    for j, m in enumerate(mods):
        t0 = time.time()
        A = A_all[m].to(dev, F64); B = B_all[m].to(dev, F64) * SCALE; out, inn = B.shape[1], A.shape[2]
        M, s2, q = lora_M(A, B); etot = s2.sum(1)
        MS = noise_M(j, out, s2[pool]); qS = q[pool][NZIDX]
        bound = 1 / math.sqrt(inn); Afr = ((torch.rand(RK, inn, generator=fgen, dtype=F64) * 2 - 1) * bound)   # PEFT's init for A
        AF[m] = Afr.float()
        AX = {"val": stackA(A[val]), "test": stackA(A[test]), "null": stackA(A[test].roll(1, 0)), "fresh": Afr.to(dev)}
        BX = {"val": stackB(B[val]), "test": stackB(B[test])}
        Mte = stackB(M[test]); et = etot[test]
        REF = {"mean": left_top(stackB(B[held]) @ stackA(A[held]), KD),
               "sec": left_top(stackB(M[held] / q[held].sqrt()[:, None, None]), KD)}
        def sub_scores(U):
            r = {}; cum = ((U.T @ Mte) ** 2).view(KD, len(test), RK).sum(2).cumsum(0) / et
            for k in KOV:
                for rn, Rf in REF.items(): r[f"ov_{rn}{k}"] = float(((U[:, :k].T @ Rf[:, :k]) ** 2).sum() / k)
                r[f"en{k}"] = float(cum[k - 1].mean())
            return r
        def stats(P, c=1.0):
            Bt = BX["test"]; num, pp, bb = (Bt * P).sum(), (P * P).sum(), (Bt * Bt).sum()
            return {"cos": float(num / (bb * pp).sqrt()), "r2": float(1 - ((Bt - c * P) ** 2).sum() / bb), "c": float(c)}
        cfit = lambda P: float((BX["val"] * P).sum() / (P * P).sum())
        Rm = {"out": out, "in": inn, "ref": {k: sub_scores(v) for k, v in REF.items()}, "sub": {}}
        for (n, d), pp_ in SUB.items():
            tr = pool[pp_]; As, Bs = stackA(A[tr]), stackB(B[tr])
            w, e = torch.linalg.eigh(As @ As.T); w = w.clamp_min(0); Be = Bs @ e
            C = {x: e.T @ (As @ AX[x].T) for x in AX}
            keep = w > 1e-10 * w.max()
            r = {"coverage": float(((C["test"][keep] ** 2) / w[keep, None]).sum() / (AX["test"] ** 2).sum())}
            Pm = {x: Be @ C[x] / n for x in AX}                               # mean update times A_x^T (no rescale yet)
            best = None; r["ridge_r2"] = {}
            for rd in RIDGES:
                g = 1 / (w + rd * w.mean()); bv = BX["val"]
                r2v = float(1 - ((bv - (Be * g) @ C["val"]) ** 2).sum() / (bv * bv).sum())
                r["ridge_r2"][rd] = stats((Be * g) @ C["test"])["r2"]
                if best is None or r2v > best[0]: best = (r2v, rd, g)
            r["ridge"] = best[1]; g = best[2]
            # ---- output directions
            U = {"mean": left_top(Be * w.sqrt(), KD), "window": left_top(Be * (w.sqrt() * g), KD),
                 "second": left_top(stackB(M[tr] / q[tr].sqrt()[:, None, None]), KD)}
            for var in ("clf1", "clfN"):
                nz, ap, an = COEF[(n, d, var)]; nzt = torch.as_tensor(nz, device=dev)
                Zc = torch.cat([stackB(M[tr]), stackB(MS[nzt])], 1)
                coef = torch.cat([(torch.as_tensor(ap, device=dev) / q[tr]).repeat_interleave(RK),
                                  (torch.as_tensor(an, device=dev) / qS[nzt]).repeat_interleave(RK)])
                U[var] = top_eig_W(Zc, coef, KD)
                if out > 1024 and not checked and (n, d, var) in ((1, 0, "clfN"), (16, 0, "clfN"), (128, 0, "clf1")):
                    Ud = top_eig_W(Zc, coef, KD, dense=True)
                    R["iter_check"][f"{m}|{n}|{var}"] = {k: float(((U[var][:, :k].T @ Ud[:, :k]) ** 2).sum() / k) for k in KOV}
                    log(f"    power iteration vs dense eigh, {m} n={n} {var}: overlap {R['iter_check'][f'{m}|{n}|{var}']}")
                del Zc
            r["dirs"] = {k: sub_scores(v) for k, v in U.items()}
            # ---- G estimates: predict the test LoRAs' B from their A
            est = {"mean_th": (Pm, 3 * inn / RK), "mean_fit": (Pm, cfit(Pm["val"])),
                   "mean_nm": (Pm, float(BX["val"].norm() / Pm["val"].norm())), "window": ({x: (Be * g) @ C[x] for x in AX}, 1.0)}
            for un, lab in (("mean", "own"), ("second", "second"), ("clf1", "clf1"), ("clfN", "clfN")):
                for k in (4, 16):
                    Uk = U[un][:, :k]; Pk = {x: Uk @ (Uk.T @ Pm[x]) for x in AX}; est[f"mean_{lab}{k}"] = (Pk, cfit(Pk["val"]))
            r["fit"] = {name: stats(P["test"], c) for name, (P, c) in est.items()}
            Pn = est["window"][0]["null"]; bt = BX["test"]
            r["fit"]["window"]["cos_null"] = float((bt * Pn).sum() / ((bt * bt).sum() * (Pn * Pn).sum()).sqrt())
            if (n, d) in EVAL_COMBOS:
                for name in EVAL_EST: BP[(name, n, d)][m] = (est[name][1] * est[name][0]["fresh"]).float().cpu()
            Rm["sub"][f"{n}_{d}"] = r
        if out > 1024: checked = True
        R["mod"][m] = Rm
        if j % 7 == 0 or j == NM - 1:
            a = Rm["sub"]["128_0"]; b1 = Rm["sub"]["1_0"]
            log(f"  {j + 1:3d}/{NM} {m:36s} n=1: cos mean {b1['fit']['mean_fit']['cos']:.3f} win {b1['fit']['window']['cos']:.3f} | "
                f"n=128: r2 mean_fit {a['fit']['mean_fit']['r2']:.3f} window {a['fit']['window']['r2']:.3f} (ridge {a['ridge']}) | "
                f"top-4 energy n=1 mean {b1['dirs']['mean']['en4']:.3f} clfN {b1['dirs']['clfN']['en4']:.3f} n=128 mean {a['dirs']['mean']['en4']:.3f} "
                f"clfN {a['dirs']['clfN']['en4']:.3f} | {time.time() - t0:.0f}s, total {mins()}")
        del A, B, M, MS
    json.dump(R, open(f"{OUT}/results.json", "w"), default=float)
    torch.save({"BP": BP, "AF": AF, "mods": mods}, f"{OUT}/fresh_B.pt")
    log(f"pass 2 done, {mins()}")
    del A_all, B_all

# ================================================================ pass 3: task accuracy through a fresh random A
if DO_EVAL:
    from transformers import AutoTokenizer, AutoModelForCausalLM
    import transformers; transformers.logging.set_verbosity_error()
    Z = torch.load(f"{OUT}/fresh_B.pt"); BP, AF = Z["BP"], Z["AF"]; assert Z["mods"] == mods
    MID = "Qwen/Qwen2.5-0.5B-Instruct"
    tok = AutoTokenizer.from_pretrained(MID); tok.padding_side = "left"
    try: model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32)
    except TypeError: model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
    model = model.to(dev).eval()
    vq = [json.loads(l) for l in open(VALPATH)][:NQ]
    prompts = [f"<|im_start|>user\n{r['messages'][0]['content']}<|im_end|>\n<|im_start|>assistant\nThe answer is " for r in vq]
    BS = 1000; batches = []
    for i in range(0, len(vq), BS):
        enc = tok(prompts[i:i + BS], return_tensors="pt", padding=True, add_special_tokens=False)
        batches.append((enc.input_ids.to(dev), enc.attention_mask.to(dev)))
    state = {"W": None}
    for m in mods:
        def hook(mod, inp, out, m=m):
            if state["W"] is None: return None
            a, b = state["W"][m]; return out + (inp[0] @ a.T) @ b.T
        model.get_submodule(m).register_forward_hook(hook)
    def parse(s):
        mm = re.search(r"-?\d[\d,]*", s); return int(mm.group().replace(",", "")) if mm else None
    def run(W):
        state["W"] = W; ok = []; i = 0
        for ids, att in batches:
            Bn = ids.shape[0]
            o = model.model(input_ids=ids, attention_mask=att, use_cache=True); past = o.past_key_values
            nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1); gen = [nxt]; a = att
            for _ in range(9):
                a = torch.cat([a, torch.ones((Bn, 1), dtype=torch.long, device=dev)], 1)
                o = model.model(input_ids=nxt[:, None], attention_mask=a, past_key_values=past, use_cache=True); past = o.past_key_values
                nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1); gen.append(nxt)
            g = torch.stack(gen, 1).cpu()
            ok += [parse(tok.decode(g[b], skip_special_tokens=True)) == vq[i + b]["ans"] for b in range(Bn)]; i += Bn
        return np.array(ok)
    EV = {}
    def rec(key, ok):
        EV[key] = {"acc": float(ok.mean()), "bits": np.packbits(ok).tobytes().hex()}
        json.dump({"NQ": len(vq), "evals": EV}, open(f"{OUT}/evals.json", "w"))
        log(f"  {key:28s} {ok.mean():.4f}   {mins()}")
    rec("base", run(None))
    for i in test[:4]:
        ad = load_file(f"{D}/lora_{i:02d}/adapter_model.safetensors")
        rec(f"trained_lora_{i}", run({m: (ad[f"base_model.model.{m}.lora_A.weight"].float().to(dev),
                                         SCALE * ad[f"base_model.model.{m}.lora_B.weight"].float().to(dev)) for m in mods}))
    AFd = {m: AF[m].to(dev) for m in mods}
    for (n, d) in EVAL_COMBOS:
        for name in EVAL_EST:
            rec(f"{name}|{n}|{d}", run({m: (AFd[m], BP[(name, n, d)][m].to(dev)) for m in mods}))
log(f"ALL DONE in {mins()}")
