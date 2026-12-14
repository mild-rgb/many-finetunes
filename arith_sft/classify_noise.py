"""Can a linear classifier tell a trained LoRA from random noise, and what does it use?

Samples (each one is a full weight update dW = (alpha/r) B A over all 168 modules, about 358M numbers):
  L  : the N trained LoRAs
  G  : dense Gaussian noise, scaled module by module to the Frobenius norm of LoRA i (sample i matches LoRA i)
  R  : random rank-16 noise B0 A0 (Gaussian factors), scaled the same way
  PD : real LoRA noise with the core cancelled: +-(dW_a - dW_b)/sqrt(2) for disjoint pairs (a, b)
Three tasks: L vs G ("gauss"), L vs R ("lowrank"), L vs PD ("pairdiff").

Classifier: L2-regularised logistic regression on the full dW, solved in the dual. With n samples the weight vector is
w = sum_s alpha_s x_s, so fitting only needs the Gram matrix K = X X^T. K is built module by module on the GPU (dense,
fp32, TF32 off) and saved per module, so more classifiers can be fit later without a GPU.

Analysis of each classifier direction w:
  from K alone: CV accuracy/AUC, learning curve (1..64 training samples per class), split-half stability (cos between
  w fit on disjoint halves), cos with the mean LoRA (the old "core") and with the class-centroid difference, how much
  of w lies along the mean / the LoRA PCs / outside the LoRA span, kernel PCA of the pooled data (which PCs separate the
  classes and which ones w uses), energy and accuracy per layer and per module type, and how alpha weights the LoRAs.
  All merged evals use repetition_penalty=1.0 (base and mean are also scored with Qwen's default 1.1, for comparison).
  dense (GPU): per-module SVD of w (PCA of each weight matrix: rank, spectrum), overlap of its top singular subspaces
  with the mean's, top output/input directions read through the tied embedding, and a functional test: merge w
  (scaled to the norm of the mean) into the base model and measure val accuracy.

Usage: python classify_noise.py ADAPTER_DIR N OUT [--quick]
  --quick: CPU test on layers 0 and 23 only, no model, no upload.
Writes OUT/{log.txt, results.json, grams.npz, betas.npz, svd_top32.npz}, then uploads OUT to HF noise_clf/.
"""
import os, sys, json, re, time, math
import numpy as np
import torch, torch.nn.functional as F
from safetensors.torch import load_file

D, N, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
QUICK = "--quick" in sys.argv
REPO = "mild-rgb/qwen2.5-0.5b-arith-lora"
os.makedirs(OUT, exist_ok=True)
DEV = "cuda" if torch.cuda.is_available() and not QUICK else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
T0 = time.time()
R = {"N": N, "quick": QUICK}

# ================================================================ adapters
cfg = json.load(open(f"{D}/lora_00/adapter_config.json")); SCALE = cfg["lora_alpha"] / cfg["r"]; RK = cfg["r"]
ads = [load_file(f"{D}/lora_{k:02d}/adapter_model.safetensors") for k in range(N)]
rx = re.compile(r"base_model\.model\.(.*)\.lora_A\.weight$")
ALLMODS = sorted(m.group(1) for k in ads[0] if (m := rx.match(k)))
MIDX = {m: i for i, m in enumerate(ALLMODS)}                       # stable index, used in the noise seeds
mods = [m for m in ALLMODS if not QUICK or ".layers.0." in m or ".layers.23." in m]
layer_of = lambda m: int(re.search(r"layers\.(\d+)\.", m).group(1))
type_of = lambda m: m.split(".")[-1]
def shape_of(m):
    return ads[0][f"base_model.model.{m}.lora_B.weight"].shape[0], ads[0][f"base_model.model.{m}.lora_A.weight"].shape[1]
log(f"device {DEV} | {N} LoRAs | {len(mods)} modules | scale {SCALE}")

# ================================================================ dense samples, one module at a time
NB = 3 * N                                    # base samples: L (0..N-1), G (N..2N-1), R (2N..3N-1)
SEED = {"G": 10_000_000, "R": 20_000_000}
def build_X(m):
    """[3N, out*in] fp32 on DEV: the N LoRAs, then N Gaussian and N rank-16 noise samples, norm-matched to each LoRA."""
    out, inn = shape_of(m)
    X = torch.empty(NB, out * inn, device=DEV)
    A = torch.stack([ad[f"base_model.model.{m}.lora_A.weight"] for ad in ads]).to(DEV).float()
    B = torch.stack([ad[f"base_model.model.{m}.lora_B.weight"] for ad in ads]).to(DEV).float()
    torch.bmm(B, A, out=X[:N].view(N, out, inn)); X[:N] *= SCALE
    del A, B
    nrm = X[:N].norm(dim=1)
    for i in range(N):
        g = torch.Generator(device=DEV).manual_seed(SEED["G"] + 1000 * i + MIDX[m])
        x = torch.randn(out * inn, generator=g, device=DEV); X[N + i] = x * (nrm[i] / x.norm())
        g = torch.Generator(device=DEV).manual_seed(SEED["R"] + 1000 * i + MIDX[m])
        x = (torch.randn(out, RK, generator=g, device=DEV) @ torch.randn(RK, inn, generator=g, device=DEV)).flatten()
        X[2 * N + i] = x * (nrm[i] / x.norm())
    return X

log("phase 1: Gram matrices")
Km = np.zeros((len(mods), NB, NB), np.float32)
fact_err = 0.0
for j, m in enumerate(mods):
    X = build_X(m)
    Km[j] = (X @ X.T).double().cpu().numpy()
    if j % 24 == 0:                            # spot check the dense fp32 LoRA block against the factored fp64 formula
        A = torch.stack([ad[f"base_model.model.{m}.lora_A.weight"] for ad in ads]).double()
        B = torch.stack([ad[f"base_model.model.{m}.lora_B.weight"] for ad in ads]).double() * SCALE
        kf = (torch.einsum("ird,jsd->ijrs", A, A) * torch.einsum("ior,jos->ijrs", B, B)).sum((2, 3)).numpy()
        fact_err = max(fact_err, float(np.abs(Km[j][:N, :N] - kf).max() / np.abs(kf).max()))
    del X
    if DEV == "cuda": torch.cuda.empty_cache()
K = Km.astype(np.float64).sum(0)
log(f"Gram done in {time.time() - T0:.0f}s | dense-vs-factored max rel err {fact_err:.2e}")
R["checks"] = {"dense_vs_factored_rel_err": fact_err}
if os.path.exists(f"{D}/gram.npz") and not QUICK:
    K0 = np.load(f"{D}/gram.npz")["K"]
    R["checks"]["vs_train_many_gram_rel_err"] = float(np.abs(K[:N, :N] - K0).max() / np.abs(K0).max())
    log(f"vs train_many gram.npz: max rel err {R['checks']['vs_train_many_gram_rel_err']:.2e}")
np.savez(f"{OUT}/grams.npz", Km=Km, mods=np.array(mods), N=N, order=np.array(["L", "G", "R"]))

KN = K[:N, :N]; E = np.diag(KN).mean(); S = (KN.sum() - np.trace(KN)) / (N * (N - 1))
R["gram_stats"] = {"E": E, "S": S, "rho": (E - S) / S}
log(f"LoRA block: E {E:.4f} S {S:.4f} rho {(E - S) / S:.2f}")
NORM = E                                       # K / NORM has LoRA self-products of about 1
Kn = K / NORM
Kl = {l: Km[[j for j, m in enumerate(mods) if layer_of(m) == l]].astype(np.float64).sum(0) / NORM
      for l in sorted({layer_of(m) for m in mods})}
Kty = {t: Km[[j for j, m in enumerate(mods) if type_of(m) == t]].astype(np.float64).sum(0) / NORM
       for t in sorted({type_of(m) for m in mods})}

# ================================================================ tasks, as rows of coefficients over the base samples
Lidx, Gidx, Ridx = np.arange(N), N + np.arange(N), 2 * N + np.arange(N)
def onehot(idx):
    C = np.zeros((len(idx), NB)); C[np.arange(len(idx)), idx] = 1; return C
def pairdiff(src):
    rows, grp = [], []
    for p in range(len(src) // 2):
        r = np.zeros(NB); r[src[2 * p]] = 2 ** -0.5; r[src[2 * p + 1]] = -2 ** -0.5
        rows += [r, -r]; grp += [p, p]
    return np.array(rows), np.array(grp)
def task(pos, neg_C, neg_groups=None):
    Cp = onehot(pos)
    if neg_groups is None: neg_groups = np.arange(len(neg_C))
    return {"C": np.vstack([Cp, neg_C]), "y": np.r_[np.ones(len(pos)), -np.ones(len(neg_C))],
            "groups": np.r_[np.arange(len(pos)), 100000 + np.asarray(neg_groups)]}
def task_pd(pos, *srcs):
    Cs, gs, off = [], [], 0
    for s in srcs:
        c, g = pairdiff(s); Cs.append(c); gs.append(g + off); off += 10000
    return task(pos, np.vstack(Cs), np.concatenate(gs))
ev, od = Lidx[0::2], Lidx[1::2]
TASKS = {
    "gauss":    {"final": task(Lidx, onehot(Gidx)), "cv": [task(Lidx, onehot(Gidx))],
                 "halves": [task(ev, onehot(Gidx[0::2])), task(od, onehot(Gidx[1::2]))]},
    "lowrank":  {"final": task(Lidx, onehot(Ridx)), "cv": [task(Lidx, onehot(Ridx))],
                 "halves": [task(ev, onehot(Ridx[0::2])), task(od, onehot(Ridx[1::2]))]},
    # pairdiff: CV/learning curve use positives from one half and noise from the other half, so no test LoRA's noise
    # was seen as a negative. Split halves use quarters, so the two fits share no LoRA at all.
    "pairdiff": {"final": task_pd(Lidx, ev, od), "cv": [task_pd(ev, od), task_pd(od, ev)],
                 "halves": [task_pd(Lidx[0::4], Lidx[1::4]), task_pd(Lidx[2::4], Lidx[3::4])]},
}

# ================================================================ dual logistic regression
def fit(Kt, y, lam, iters=500):
    Kt = torch.tensor(Kt); y = torch.tensor(y)
    a = torch.zeros(len(y), dtype=torch.float64, requires_grad=True); b = torch.zeros(1, dtype=torch.float64, requires_grad=True)
    opt = torch.optim.LBFGS([a, b], lr=1, max_iter=iters, line_search_fn="strong_wolfe",
                            tolerance_grad=1e-10, tolerance_change=1e-14, history_size=50)
    def closure():
        opt.zero_grad(); f = Kt @ a + b
        loss = F.softplus(-y * f).mean() + 0.5 * lam * a @ Kt @ a; loss.backward(); return loss
    opt.step(closure)
    return a.detach().numpy(), float(b.detach())
def auc(f, y):
    p, n = f[y > 0], f[y < 0]
    return float((p[:, None] > n[None]).mean() + 0.5 * (p[:, None] == n[None]).mean())
def gk(Kb, Ca, Cb): return Ca @ Kb @ Cb.T       # task kernel from a base kernel
def folds(t, k, rng):
    fold = np.empty(len(t["y"]), int)
    for cls in (1, -1):
        g = np.unique(t["groups"][t["y"] == cls]); rng.shuffle(g); fm = {x: i % k for i, x in enumerate(g)}
        for s in np.where(t["y"] == cls)[0]: fold[s] = fm[t["groups"][s]]
    return fold
def cv(t, lam, Kb=None, k=5, seed=0):
    Kb = Kn if Kb is None else Kb
    k = min(k, len(np.unique(t["groups"][t["y"] < 0])), int((t["y"] > 0).sum()))
    fold = folds(t, k, np.random.default_rng(seed)); f = np.zeros(len(t["y"]))
    for q in range(k):
        tr, te = fold != q, fold == q
        a, b = fit(gk(Kb, t["C"][tr], t["C"][tr]), t["y"][tr], lam)
        f[te] = gk(Kb, t["C"][te], t["C"][tr]) @ a + b
    y = t["y"]
    return {"acc": float(((f > 0) == (y > 0)).mean()), "auc": auc(f, y),
            "logloss": float(F.softplus(torch.tensor(-y * f)).mean()), "k": k}
def curve(t, lam, ns, Kb=None, draws=20, seed=1, pd=False):
    Kb = Kn if Kb is None else Kb
    rng = np.random.default_rng(seed); y, grp = t["y"], t["groups"]
    gp, gn = np.unique(grp[y > 0]), np.unique(grp[y < 0]); res = {}
    for n in ns:
        nneg = math.ceil(n / 2) if pd else n
        if n >= len(gp) or nneg >= len(gn): continue
        accs, aucs = [], []
        for _ in range(draws):
            trg = set(rng.choice(gp, n, replace=False)) | set(rng.choice(gn, nneg, replace=False))
            tr = np.array([g in trg for g in grp]); te = ~tr
            a, b = fit(gk(Kb, t["C"][tr], t["C"][tr]), y[tr], lam)
            f = gk(Kb, t["C"][te], t["C"][tr]) @ a + b
            accs.append(((f > 0) == (y[te] > 0)).mean()); aucs.append(auc(f, y[te]))
        res[n] = {"acc": float(np.mean(accs)), "acc_min": float(np.min(accs)), "auc": float(np.mean(aucs))}
    return res

# ================================================================ phase 1b: fit and analyse from the Gram matrix
log("phase 1b: classifiers")
LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
NS = [1, 2, 4, 8, 16, 32, 64]
mu = np.zeros(NB); mu[Lidx] = 1 / N                       # the mean LoRA, as base coefficients
def ip(b1, b2, Kb=None): return float(b1 @ (Kn if Kb is None else Kb) @ b2)
def cos(b1, b2, Kb=None): return ip(b1, b2, Kb) / math.sqrt(ip(b1, b1, Kb) * ip(b2, b2, Kb))
vals = [json.loads(l) for l in open(f"{D}/val.jsonl")] if os.path.exists(f"{D}/val.jsonl") else []
vacc = np.array([v["val_acc"] for v in sorted(vals, key=lambda v: v["lora"])][:N]) if len(vals) >= N else None
def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])
# LoRA PCs (centred), for decomposing w
H = np.eye(N) - 1 / N
ew, evec = np.linalg.eigh(H @ Kn[:N, :N] @ H); order = np.argsort(ew)[::-1]; ew, evec = ew[order], evec[:, order]
LPC = []
for k in range(min(20, N - 1)):
    u = np.zeros(NB); u[Lidx] = evec[:, k] / math.sqrt(ew[k]); LPC.append(u)
R["lora_pca_eigs"] = (ew[:20] / ew[ew > 0].sum()).tolist()
KLLpinv = np.linalg.pinv(Kn[:N, :N], rcond=1e-10)

BETAS = {"mean": mu}
R["tasks"] = {}
for name, T in TASKS.items():
    t0 = time.time(); r = {}
    # lambda by CV log-loss
    r["cv"] = {}
    for lam in LAMS:
        cs = [cv(t, lam) for t in T["cv"]]
        r["cv"][lam] = {k: float(np.mean([c[k] for c in cs])) for k in ("acc", "auc", "logloss")}
    lam = min(LAMS, key=lambda l: r["cv"][l]["logloss"]); r["lambda"] = lam
    r["curve"] = curve(T["cv"][0], lam, NS, pd=(name == "pairdiff"))
    # final fit and its direction in base coefficients
    t = T["final"]; a, b = fit(gk(Kn, t["C"], t["C"]), t["y"], lam); beta = t["C"].T @ a; BETAS[name] = beta
    f = gk(Kn, t["C"], t["C"]) @ a + b
    r["train_acc"] = float(((f > 0) == (t["y"] > 0)).mean())
    r["margin"] = {"pos_mean": float(f[t["y"] > 0].mean()), "pos_min": float(f[t["y"] > 0].min()),
                   "neg_mean": float(f[t["y"] < 0].mean()), "neg_max": float(f[t["y"] < 0].max())}
    # stability across lambda and halves
    r["cos_across_lambda"] = {}
    for l2 in LAMS:
        a2, _ = fit(gk(Kn, t["C"], t["C"]), t["y"], l2); r["cos_across_lambda"][l2] = cos(beta, t["C"].T @ a2)
    hb = []
    for h in T["halves"]:
        ah, _ = fit(gk(Kn, h["C"], h["C"]), h["y"], lam); hb.append(h["C"].T @ ah)
    r["split_half_cos"] = cos(hb[0], hb[1])
    h0, h1 = T["halves"]                                              # same check for the plain mean of each half
    r["split_half_cos_mean"] = cos(h0["C"][h0["y"] > 0].mean(0), h1["C"][h1["y"] > 0].mean(0))
    # what w is made of
    pos, neg = t["C"][t["y"] > 0].mean(0), t["C"][t["y"] < 0].mean(0)
    bL = np.zeros(NB); bL[Lidx] = beta[Lidx]
    kb = Kn[:N] @ beta
    r["cos_with_mean"] = cos(beta, mu)
    r["cos_with_centroid_diff"] = cos(beta, pos - neg)
    r["share_from_lora_coeffs"] = ip(bL, bL) / ip(beta, beta)        # energy of the part built from LoRA samples
    r["share_in_lora_span"] = float(kb @ KLLpinv @ kb) / ip(beta, beta)
    r["share_along_mean"] = r["cos_with_mean"] ** 2
    r["share_along_lora_pcs"] = [ip(beta, u) ** 2 / ip(beta, beta) for u in LPC]
    al = beta[Lidx] * N                                               # LoRA weights, mean 1 if w were the plain mean
    r["lora_weights"] = {"mean": float(al.mean()), "cv": float(al.std() / abs(al.mean())), "min": float(al.min()),
                         "max": float(al.max()), "frac_negative": float((al < 0).mean())}
    if vacc is not None:
        r["lora_weights"]["spearman_with_val_acc"] = spearman(al, vacc)
    # kernel PCA of the pooled task data
    Kt = gk(Kn, t["C"], t["C"]); n = len(t["y"]); Hn = np.eye(n) - 1 / n
    w_, v_ = np.linalg.eigh(Hn @ Kt @ Hn); o = np.argsort(w_)[::-1]; w_, v_ = w_[o], v_[:, o]
    kp = []
    for k in range(10):
        sc = math.sqrt(max(w_[k], 0)) * v_[:, k]
        p_, n_ = sc[t["y"] > 0], sc[t["y"] < 0]
        dprime = float((p_.mean() - n_.mean()) / math.sqrt(0.5 * (p_.var() + n_.var()) + 1e-30))
        u = t["C"].T @ (Hn @ v_[:, k]) / math.sqrt(max(w_[k], 1e-30))
        kp.append({"var_share": float(w_[k] / w_[w_ > 0].sum()), "dprime": dprime, "cos_w": ip(beta, u) / math.sqrt(ip(beta, beta)),
                   "cos_mean": cos(u, mu)})
    r["kpca"] = kp
    # per layer / per type: share of w's energy vs the mean's, and few-shot accuracy using only that part
    r["layers"] = {l: {"w_share": ip(beta, beta, Kb) / ip(beta, beta), "mean_share": ip(mu, mu, Kb) / ip(mu, mu),
                       "cos_w_mean": cos(beta, mu, Kb),
                       "curve": curve(T["cv"][0], lam, [1, 4], Kb=Kb, draws=10, pd=(name == "pairdiff"))}
                   for l, Kb in Kl.items()}
    r["types"] = {ty: {"w_share": ip(beta, beta, Kb) / ip(beta, beta), "mean_share": ip(mu, mu, Kb) / ip(mu, mu),
                       "cos_w_mean": cos(beta, mu, Kb),
                       "curve": curve(T["cv"][0], lam, [1, 4], Kb=Kb, draws=10, pd=(name == "pairdiff"))}
                  for ty, Kb in Kty.items()}
    R["tasks"][name] = r
    c1 = r["curve"].get(1, {}).get("acc", float("nan"))
    log(f"{name:8s} lam {lam:g} | CV acc {r['cv'][lam]['acc']:.3f} auc {r['cv'][lam]['auc']:.3f} | 1-shot acc {c1:.3f} | "
        f"cos(w, mean) {r['cos_with_mean']:.3f} | split-half cos {r['split_half_cos']:.3f} | "
        f"from LoRAs {r['share_from_lora_coeffs']:.3f} | {time.time() - t0:.0f}s")
    if name in ("gauss", "lowrank"):
        BETAS[name + "_Lpart"] = bL
# LDA: the noise-aware linear classifier, w = (Sigma_noise + gamma I)^-1 mean. Sigma_noise is estimated from one-sign
# pair differences (real LoRA noise, core cancelled). Woodbury keeps it in the Gram space:
# beta = mu - Z^T (gamma I + Z K Z^T)^-1 Z K mu  (times 1/gamma, dropped: only the direction matters).
def lda_beta(idx, gam_rel):
    Z, _ = pairdiff(idx); Z = Z[0::2] / math.sqrt(len(Z) // 2)
    m = np.zeros(NB); m[idx] = 1 / len(idx)
    G = Z @ Kn @ Z.T; gam = gam_rel * np.trace(G) / len(G)
    return m - Z.T @ np.linalg.solve(gam * np.eye(len(G)) + G, Z @ Kn @ m)
R["lda"] = {}
for g in (1.0, 0.1, 0.01):
    b_ = lda_beta(Lidx, g); BETAS[f"lda_g{g:g}"] = b_
    he, ho = lda_beta(ev, g), lda_beta(od, g)
    R["lda"][g] = {"cos_with_mean": cos(b_, mu), "split_half_cos": cos(he, ho),
                   "split_half_cos_mean": cos(onehot(ev).mean(0), onehot(od).mean(0))}
    log(f"LDA gamma {g:g}: cos(w, mean) {R['lda'][g]['cos_with_mean']:.3f} | split-half cos {R['lda'][g]['split_half_cos']:.3f} "
        f"(plain mean: {R['lda'][g]['split_half_cos_mean']:.3f})")
R["cos_between"] = {f"{a}|{b}": cos(BETAS[a], BETAS[b]) for i, a in enumerate(BETAS) for b in list(BETAS)[i + 1:]}
np.savez(f"{OUT}/betas.npz", **BETAS)
json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)

# ================================================================ phase 2: dense directions, per-module SVD
log("phase 2: dense directions + SVD")
VN = list(BETAS)
Bt = torch.tensor(np.stack([BETAS[v] for v in VN]), dtype=torch.float32, device=DEV)    # [V, NB]
dense = {v: {} for v in VN}; svd = {v: {} for v in VN}; R["svd"] = {v: {} for v in VN}
for m in mods:
    X = build_X(m); out, inn = shape_of(m)
    W = (Bt @ X).view(len(VN), out, inn); del X
    U, Sv, Vh = torch.linalg.svd(W, full_matrices=False)
    for i, v in enumerate(VN):
        dense[v][m] = W[i].cpu()
        s2 = (Sv[i] ** 2).cpu().numpy(); tot = s2.sum(); cum = np.cumsum(s2) / tot; p = s2 / tot
        st = {"sq": float(tot), "top1": float(p[0]), "k50": int(np.searchsorted(cum, 0.5) + 1),
              "k90": int(np.searchsorted(cum, 0.9) + 1), "k99": int(np.searchsorted(cum, 0.99) + 1),
              "eff_rank": float(np.exp(-(p[p > 0] * np.log(p[p > 0])).sum()))}
        if v != "mean":
            j = VN.index("mean")
            st["cos_mean"] = float((W[i] * W[j]).sum() / (W[i].norm() * W[j].norm()))
            st["overlap8_out"] = float((U[i][:, :8].T @ U[j][:, :8]).pow(2).sum() / 8)
            st["overlap8_in"] = float((Vh[i][:8] @ Vh[j][:8].T).pow(2).sum() / 8)
        R["svd"][v][m] = st
        svd[v][m] = (U[i][:, :32].float().cpu(), Sv[i][:32].float().cpu(), Vh[i][:32].float().cpu())
    del W, U, Sv, Vh
    if DEV == "cuda": torch.cuda.empty_cache()
R["checks"]["dense_vs_gram_norm"] = {v: sum(R["svd"][v][m]["sq"] for m in mods) / (ip(BETAS[v], BETAS[v]) * NORM) for v in VN}
log("dense ||w||^2 / gram ||w||^2:", {v: round(x, 5) for v, x in R["checks"]["dense_vs_gram_norm"].items()})
for v in VN:
    st = R["svd"][v]
    log(f"{v:14s} median over modules: eff_rank {np.median([s['eff_rank'] for s in st.values()]):.1f} "
        f"k90 {np.median([s['k90'] for s in st.values()]):.0f} top1 {np.median([s['top1'] for s in st.values()]):.3f}"
        + (f" | cos_mean {np.median([s['cos_mean'] for s in st.values()]):.3f} overlap8 out "
           f"{np.median([s['overlap8_out'] for s in st.values()]):.2f} in {np.median([s['overlap8_in'] for s in st.values()]):.2f}"
           if v != "mean" else ""))
np.savez(f"{OUT}/svd_top32.npz", **{f"{v}|{m}|{k}": t.half().numpy() for v in VN for m in mods
                                    for k, t in zip("USV", svd[v][m])})
json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)

# ================================================================ phase 3: read directions through the embedding; merge and eval
if not QUICK:
    log("phase 3: token readout + merged evals")
    from transformers import AutoTokenizer, AutoModelForCausalLM
    MID = "Qwen/Qwen2.5-0.5B-Instruct"; PREFILL = "The answer is "
    tok = AutoTokenizer.from_pretrained(MID); tok.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).cuda().eval()
    emb = model.model.embed_tokens.weight.data; normw = model.model.norm.weight.data
    R["tokens"] = {v: {} for v in VN}
    for v in VN:
        for L in (20, 21, 22, 23):                       # output side: what the update writes into the residual stream
            for t in ("mlp.down_proj", "self_attn.o_proj"):
                m = f"model.layers.{L}.{t}"; U, Sv, _ = svd[v][m]; lst = []
                for k in range(3):
                    lg = emb @ (normw * U[:, k].cuda())
                    lst.append({"sv": float(Sv[k]), "plus": [tok.decode([i]) for i in torch.topk(lg, 10).indices.tolist()],
                                "minus": [tok.decode([i]) for i in torch.topk(-lg, 10).indices.tolist()]})
                R["tokens"][v]["out " + m] = lst
        for t in ("self_attn.q_proj", "self_attn.k_proj", "mlp.gate_proj", "mlp.up_proj"):   # input side, layer 0
            m = f"model.layers.0.{t}"; _, Sv, Vh = svd[v][m]
            g = model.get_submodule("model.layers.0.input_layernorm").weight.data; lst = []
            for k in range(2):
                lg = emb @ (g * Vh[k].cuda())
                lst.append({"sv": float(Sv[k]), "plus": [tok.decode([i]) for i in torch.topk(lg, 10).indices.tolist()],
                            "minus": [tok.decode([i]) for i in torch.topk(-lg, 10).indices.tolist()]})
            R["tokens"][v]["in " + m] = lst
        o = R["tokens"][v]["out model.layers.23.mlp.down_proj"][0]
        log(f"{v:14s} L23 down_proj dir 1: + {o['plus'][:6]} | - {o['minus'][:6]}")

    W0 = {m: model.get_submodule(m).weight.data.clone() for m in mods}
    def set_delta(d, c=1.0):
        for m in mods:
            w = model.get_submodule(m).weight.data; w.copy_(W0[m])
            if d is not None: w.add_(d[m].cuda(), alpha=c)
    def prompt(q): return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{PREFILL}"
    def parse(s):
        mm = re.search(r"-?\d[\d,]*", s); return int(mm.group().replace(",", "")) if mm else None
    def load(name): return [json.loads(l) for l in open(f"/content/arith_sft/{name}.jsonl")]
    val, test = load("val")[:500], load("test")
    @torch.no_grad()
    def evaluate(rows, bs=250, rp=1.0):
        # rp: repetition penalty. Qwen's generation_config sets 1.1, which every earlier eval in this project used.
        ok = 0
        for i in range(0, len(rows), bs):
            ch = rows[i:i + bs]
            enc = tok([prompt(r["messages"][0]["content"]) for r in ch], return_tensors="pt", padding=True,
                      add_special_tokens=False).to("cuda")
            g = model.generate(**enc, max_new_tokens=10, do_sample=False, pad_token_id=tok.pad_token_id,
                               repetition_penalty=rp)
            ok += sum(parse(tok.decode(s[enc.input_ids.shape[1]:], skip_special_tokens=True)) == r["ans"] for r, s in zip(ch, g))
        return ok / len(rows)
    mean_norm = math.sqrt(ip(mu, mu) * NORM)
    R["evals"] = {}
    set_delta(None); R["evals"]["base rp1.1"] = evaluate(val, rp=1.1); R["evals"]["base"] = evaluate(val)
    log(f"base val {R['evals']['base']:.3f} (with repetition penalty 1.1: {R['evals']['base rp1.1']:.3f})")
    set_delta(dense["mean"]); R["evals"]["mean x1 rp1.1"] = evaluate(val, rp=1.1); R["evals"]["mean x1"] = evaluate(val)
    log(f"mean x1 val {R['evals']['mean x1']:.3f} (with repetition penalty 1.1: {R['evals']['mean x1 rp1.1']:.3f})")
    for v in VN:
        if v == "mean": continue
        c0 = mean_norm / math.sqrt(ip(BETAS[v], BETAS[v]) * NORM)      # puts w at the norm of the mean
        for c in (0.5, 1, 2, 4):
            set_delta(dense[v], c * c0); a_ = evaluate(val); R["evals"][f"{v} x{c}"] = a_
            log(f"{v} (norm of mean) x{c}: val {a_:.3f}")
    R["test"] = {}
    for name, d, c in [("base", None, 1), ("mean", dense["mean"], 1)] + \
                      [(v, dense[v], max((0.5, 1, 2, 4), key=lambda c: R["evals"][f"{v} x{c}"]) *
                        mean_norm / math.sqrt(ip(BETAS[v], BETAS[v]) * NORM)) for v in VN if v != "mean"]:
        set_delta(d, c); R["test"][name] = evaluate(test); log(f"test {name}: {R['test'][name]:.3f}")
    json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)

log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")
if not QUICK:
    from huggingface_hub import HfApi
    for k in range(5):
        try:
            HfApi().upload_folder(folder_path=OUT, path_in_repo="noise_clf", repo_id=REPO, commit_message="noise classifier results")
            log("uploaded to HF noise_clf/"); break
        except Exception as e:
            log(f"upload failed ({k}): {e!r}"[:300]); time.sleep(60 * (k + 1))
