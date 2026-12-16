"""Fit the predictors on the tables made by predictor.py (labels, gram) and write what they found as text/JSON.

Every predictor is a kernel ridge regression (a linear model in some feature of the weights, solved through the [N, N]
table of inner products of that feature), tested on held-out SEEDS (5 folds by seed mod 5: a seed has the same A init and
data order at every step count, so all its LoRAs go to the same fold). The ridge strength is picked on inner folds.

Part A  step count from one LoRA's weights. Features, each with the per-module size divided out unless it says "size":
          size     log |dW| of the 168 modules               lin   the update itself, each module scaled to length 1
          out      output-side second moment dW dW^T         in    input-side second moment dW^T dW
          a        the A matrices alone (A^T A)
        5-way accuracy and confusion; R^2 of log2(steps); the same per module type, per layer and per single module;
        a nearest-class-mean classifier on 'lin' (the predictor that only knows the five G directions); and how much
        of the trained linear predictor's weight vector is just a blend of the class means.
Part B  among LoRAs with the same step count, how well does each do arithmetic (targets z-scored within step count):
        mean loss, accuracy, the same per operation, and the main axes of variation of the per-question losses.
        Features: size, dose (how much of the shared update G of its own step count a LoRA carries, per module),
        dose5 (the same toward all five G's), cos (direction match to its own G), and the lin / out / in / a kernels.
        Also: how repeatable a LoRA's score is across questions and across step counts (same seed).

Usage: python predictor_fit.py OUT [A] [B]
"""
import os, sys, json, time
import numpy as np, torch

OUT = sys.argv[1]; PARTS = sys.argv[2:] or ["A", "B"]
dev = os.environ.get("FIT_DEV", "cuda"); torch.set_grad_enabled(False); torch.set_num_threads(int(os.environ.get("FIT_THREADS", 8)))
meta = json.load(open(f"{OUT}/index.json")); INDEX = meta["index"]; names = meta["names"]; N = len(INDEX)
steps = np.array([s for s, k in INDEX]); seeds = np.array([k for s, k in INDEX]); STEPS = sorted(set(steps.tolist()))
TYPES = ["q", "k", "v", "o", "gate", "up", "down"]; mtype = np.array([n.split(".")[-1].replace("_proj", "") for n in names])
mlayer = np.array([int(n.split(".")[1]) for n in names]); M = len(names)
fold = seeds % 5
T0 = time.time(); logf = open(f"{OUT}/fit_log.txt", "a")
def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
RES = json.load(open(f"{OUT}/fit.json")) if os.path.exists(f"{OUT}/fit.json") else {}
def save(): json.dump(RES, open(f"{OUT}/fit.json", "w"))

from concurrent.futures import ThreadPoolExecutor
def gram(kind):
    with ThreadPoolExecutor(8) as ex: return np.stack(list(ex.map(lambda mi: np.load(f"{OUT}/gram/{mi:03d}_{kind}.npy"), range(M))))     # [M, N, N] float64
LIGHT = set(PARTS) <= {"A3"}                                                               # A3 needs no pairwise tables
t = time.time(); G = {"lin": gram("lin") if not LIGHT else np.ones((M, 1, 1)) * np.ones((1, N, N))[:, :1, :1]}
D = np.stack([np.diagonal(G["lin"][m]) for m in range(M)]).copy() if not LIGHT else np.ones((M, N))    # [M, N]  |dW|^2
def normed(kind):
    """Per-module kernels of size-free features: lin / (|i||j|); the quadratic ones / (|i|^2 |j|^2); a: / its own diagonal."""
    K = gram(kind)
    for m in range(M):
        d = np.sqrt(D[m]) if kind == "lin" else (D[m] if kind in ("out", "in") else np.sqrt(np.diagonal(K[m])))
        K[m] /= d[:, None] * d[None, :]
    return K
KN = {k: normed(k) for k in ("lin", "out", "in", "a")} if not LIGHT else {}
log(f"grams loaded {time.time() - t:.0f}s")
T = lambda x: torch.as_tensor(x, dtype=torch.float64, device=dev)
I = lambda x: torch.as_tensor(np.asarray(x), dtype=torch.long, device=dev)
sub = lambda K, a, b: K[I(a)[:, None], I(b)[None, :]]

# ------------------------------------------------------------------ kernel ridge with nested choice of the ridge strength
LAMS = 10.0 ** np.arange(-5, 2.01, 0.5)
def center(K, tr, groups=None):
    """Remove the mean feature vector of the training rows (per group if groups is given) from every row, in kernel form."""
    K = T(K); n = K.shape[0]
    if groups is None: groups = np.zeros(n, int)
    Mx = torch.zeros((n, n), dtype=torch.float64, device=dev)         # row i of Mx: averaging weights over train rows of i's group
    for g in np.unique(groups):
        idx = np.where(groups == g)[0]; tri = np.intersect1d(idx, tr)
        Mx[I(idx)[:, None], I(tri)[None, :]] = 1.0 / len(tri)
    H = torch.eye(n, dtype=torch.float64, device=dev) - Mx
    return H @ K @ H.T
def krr_fit_predict(K, Y, tr, te, lam_rel):
    Ktr = sub(K, tr, tr); sc = Ktr.diagonal().mean(); Kte = sub(K, te, tr); Ytr = Y[I(tr)]
    if len(lam_rel) == 1:
        return (Kte @ torch.linalg.solve(Ktr + lam_rel[0] * sc * torch.eye(len(tr), dtype=torch.float64, device=dev), Ytr))[None]
    w, Q = torch.linalg.eigh(Ktr); QtY = Q.T @ Ytr; out = []
    for lr in lam_rel:
        al = Q @ (QtY / (w.clamp_min(0) + lr * sc)[:, None]); out.append(Kte @ al)
    return torch.stack(out)                                                                  # [L, n_te, k]
def krr_cv(Kraw, Y, groups=None, idx=None, nested=True, ycenter_groups=None):
    """Held-out-seed predictions for every row in idx. Y [N, k]. Returns pred [N, k] (rows outside idx are nan), chosen lambdas."""
    idx = np.arange(N) if idx is None else idx; Y = T(Y); pred = torch.full(Y.shape, float("nan"), dtype=torch.float64, device=dev); chosen = []
    yg = np.zeros(N, int) if ycenter_groups is None else ycenter_groups
    def ymean(tr):
        mu = torch.zeros_like(Y)
        for g in np.unique(yg[idx]):
            mu[I(np.where(yg == g)[0])] = Y[I(np.intersect1d(tr, np.where(yg == g)[0]))].mean(0)
        return mu
    for f in range(5):
        te = idx[fold[idx] == f]; tr = idx[fold[idx] != f]
        if nested:
            err = 0
            for g in range(5):
                if g == f: continue
                itr = tr[fold[tr] != g]; ite = tr[fold[tr] == g]
                Kc = center(Kraw, itr, groups); mu = ymean(itr)
                P = krr_fit_predict(Kc, Y - mu, itr, ite, LAMS); err = err + ((P - (Y - mu)[I(ite)][None]) ** 2).sum(1)      # [L, k]
            best = err.argmin(0)                                                              # per target
            Kc = center(Kraw, tr, groups); mu = ymean(tr)
            P = krr_fit_predict(Kc, Y - mu, tr, te, LAMS)
            pred[I(te)] = P[best, :, torch.arange(Y.shape[1], device=dev)].T + mu[I(te)]; chosen.append(LAMS[best.cpu().numpy()].tolist())
        else:
            Kc = center(Kraw, tr, groups); mu = ymean(tr)
            pred[I(te)] = krr_fit_predict(Kc, Y - mu, tr, te, [1e-2])[0] + mu[I(te)]
    return pred.cpu().numpy(), chosen
def r2(y, p, base):
    return float(1 - ((y - p) ** 2).sum() / ((y - base) ** 2).sum())
def fold_base(y, idx):
    """For each row of idx: the mean of y over the rows of idx in the other folds (what a predictor with no features says)."""
    b = np.zeros(len(idx))
    for f in range(5): b[fold[idx] == f] = y[idx][fold[idx] != f].mean()
    return b

def feat_kernel(X):
    """Linear kernel of explicit features [N, p] after standardising the columns."""
    X = (X - X.mean(0)) / (X.std(0) + 1e-12); return X @ X.T / X.shape[1]

sel_all = np.ones(M, bool)
def ksum(kind, sel=sel_all): return KN[kind][sel].sum(0)

# ================================================================== Part A: step count
if "A" in PARTS or "A2" in PARTS or "A3" in PARTS:
    A = RES.get("A", {})
    Y1 = np.eye(5)[np.searchsorted(STEPS, steps)]; ylog = np.log2(steps)[:, None].astype(float)
    cls = np.searchsorted(STEPS, steps)
    def clf(K, nested=True):
        p, lam = krr_cv(K, np.concatenate([Y1, ylog], 1), nested=nested)
        pc = p[:, :5].argmax(1); conf = np.zeros((5, 5), int)
        for a, b in zip(cls, pc): conf[a, b] += 1
        pr = np.abs(p[:, 5:6] - np.log2(STEPS)[None, :]).argmin(1)                           # class nearest to the predicted log2(steps)
        return {"acc": float((pc == cls).mean()), "conf": conf.tolist(), "r2_log2steps": r2(ylog[:, 0], p[:, 5], ylog.mean()),
                "acc_reg": float((pr == cls).mean())}
    logsize = 0.5 * np.log(D.T)                                                               # [N, M]
if "A2" in PARTS:                                                                             # size features only (quick)
    for nm, X in (("size_total", 0.5 * np.log(D.sum(0))[:, None]), ("size", logsize), ("size_pattern", logsize - logsize.mean(1, keepdims=True))):
        A[nm] = clf(feat_kernel(X)); log(f"A {nm}: acc {A[nm]['acc']:.4f} acc via regression {A[nm]['acc_reg']:.4f} R2 {A[nm]['r2_log2steps']:.4f}")
    A["size_by_step"] = {str(s): {"mean_log_total": float(0.5 * np.log(D.sum(0))[steps == s].mean()), "sd": float(0.5 * np.log(D.sum(0))[steps == s].std())} for s in STEPS}
    log("A total size by step (mean, sd of log |dW|):", A["size_by_step"])
    RES["A"] = A; save()
if "A" in PARTS:
    A["size_total"] = clf(feat_kernel(0.5 * np.log(D.sum(0))[:, None])); log("A size_total", A["size_total"]["acc"])
    A["size"] = clf(feat_kernel(logsize)); log("A size (168 module sizes)", A["size"]["acc"])
    # size pattern with the overall size removed: which modules are relatively big
    A["size_pattern"] = clf(feat_kernel(logsize - logsize.mean(1, keepdims=True))); log("A size pattern (total removed)", A["size_pattern"]["acc"])
    for kind in ("lin", "out", "in", "a"):
        A[kind] = clf(ksum(kind)); log(f"A {kind}: acc {A[kind]['acc']:.4f} R2 {A[kind]['r2_log2steps']:.4f} conf {A[kind]['conf']}")
        A[kind + "_type"] = {}
        for ty in TYPES:
            A[kind + "_type"][ty] = clf(ksum(kind, mtype == ty), nested=False)
        log(f"A {kind} by type:", {ty: round(A[kind + '_type'][ty]['acc'], 3) for ty in TYPES})
        A[kind + "_layer"] = [clf(ksum(kind, mlayer == l), nested=False)["acc"] for l in range(mlayer.max() + 1)]
        log(f"A {kind} by layer:", [round(x, 3) for x in A[kind + "_layer"]])
        A[kind + "_module"] = [clf(KN[kind][m], nested=False)["acc"] for m in range(M)]
        log(f"A {kind} single module: min {min(A[kind + '_module']):.3f} median {np.median(A[kind + '_module']):.3f} max {max(A[kind + '_module']):.3f}")
        RES["A"] = A; save()
    A["size_module"] = [clf(feat_kernel(logsize[:, [m]]), nested=False)["acc"] for m in range(M)]
    # nearest class mean on 'lin' (cosine to the mean direction of each class, means from the training seeds only)
    K = ksum("lin"); pc = np.zeros(N, int); share = []
    for f in range(5):
        te = np.where(fold == f)[0]; tr = np.where(fold != f)[0]; sc = np.zeros((len(te), 5))
        for c in range(5):
            j = tr[cls[tr] == c]; Kjj = K[np.ix_(j, j)]; n = len(j)
            gg = (Kjj.sum() - np.trace(Kjj)) / (n * (n - 1))                                  # |class mean|^2 without the noise
            sc[:, c] = K[np.ix_(te, j)].mean(1) / np.sqrt(gg)
        pc[te] = sc.argmax(1)
        # the trained linear predictor of log2(steps): share of its weight vector that is a blend of the five class means
        Kc = center(K, tr); yt = T(ylog) - T(ylog)[tr].mean()
        Ktr = sub(Kc, tr, tr); al = torch.linalg.solve(Ktr + 1e-2 * Ktr.diagonal().mean() * torch.eye(len(tr), dtype=torch.float64, device=dev), yt[I(tr)])[:, 0]
        ab = al.clone()
        for c in range(5):
            mk = torch.as_tensor(cls[tr] == c, device=dev); ab[mk] = al[mk].mean()
        share.append(float((ab @ Ktr @ ab) / (al @ Ktr @ al)))
    conf = np.zeros((5, 5), int)
    for a, b in zip(cls, pc): conf[a, b] += 1
    A["lin_nearest_mean"] = {"acc": float((pc == cls).mean()), "conf": conf.tolist()}; A["lin_classmean_share"] = share
    log(f"A nearest class mean on lin: acc {A['lin_nearest_mean']['acc']:.4f} conf {conf.tolist()} | class-mean share of the trained predictor {np.round(share, 3).tolist()}")
    RES["A"] = A; save()

if "A3" in PARTS:                                                                             # the shape of each update, no directions
    A = RES.get("A", {}); sv = np.load(f"{OUT}/spectrum.npy").astype(np.float64)              # [N, M, r]
    sh = sv ** 2 / (sv ** 2).sum(2, keepdims=True)                                            # share of each singular direction in |dW|^2
    X = np.log(sh + 1e-12)
    A["spec"] = clf(feat_kernel(X.reshape(N, -1))); log(f"A spectrum shape (16 shares x 168 modules): acc {A['spec']['acc']:.4f} via regression {A['spec']['acc_reg']:.4f} R2 {A['spec']['r2_log2steps']:.4f}")
    A["spec_type"] = {ty: clf(feat_kernel(X[:, mtype == ty].reshape(N, -1)), nested=False) for ty in TYPES}
    log("A spectrum by type:", {ty: (round(A["spec_type"][ty]["acc"], 3), round(A["spec_type"][ty]["acc_reg"], 3)) for ty in TYPES})
    A["spec_module"] = [clf(feat_kernel(X[:, m]), nested=False) for m in range(M)]
    log(f"A spectrum single module: acc median {np.median([x['acc'] for x in A['spec_module']]):.3f} via regression median {np.median([x['acc_reg'] for x in A['spec_module']]):.3f} max {max(x['acc_reg'] for x in A['spec_module']):.3f}")
    A["spec_top1_by_step"] = {str(s): float(sh[steps == s][:, :, 0].mean()) for s in STEPS}
    A["spec_effrank_by_step"] = {str(s): float((1 / (sh[steps == s] ** 2).sum(2)).mean()) for s in STEPS}
    A["spec_top1_by_step_type"] = {str(s): {ty: float(sh[steps == s][:, mtype == ty, 0].mean()) for ty in TYPES} for s in STEPS}
    log("A share of the top singular direction by step:", A["spec_top1_by_step"], "| effective rank:", A["spec_effrank_by_step"])
    RES["A"] = A; save()

# ================================================================== Part B: skill within a step count
if "B" in PARTS:
    B = {}
    while not os.path.exists(f"{OUT}/labels_meta.json"): time.sleep(5)                         # the labels stage may still be running
    loss = np.load(f"{OUT}/loss.npy").astype(np.float64); ok = np.load(f"{OUT}/ok.npy").astype(np.float64)
    grp = np.array(json.load(open(f"{OUT}/labels_meta.json"))["groups"]); GR = ["add", "sub_pos", "sub_neg", "mul", "div"]
    tg = {"loss": loss.mean(1), "acc": ok.mean(1)}
    for g in GR: tg[f"loss_{g}"] = loss[:, grp == g].mean(1); tg[f"acc_{g}"] = ok[:, grp == g].mean(1)
    TN = list(tg); Yraw = np.stack([tg[k] for k in TN], 1)
    def zs(Y):
        Z = Y.copy()
        for s in STEPS:
            m = steps == s; Z[m] = (Y[m] - Y[m].mean(0)) / (Y[m].std(0) + 1e-12)
        return Z
    Y = zs(Yraw)
    # --- description of the targets
    desc = {"targets": TN, "mean": {}, "sd": {}}
    for s in STEPS:
        m = steps == s; desc["mean"][s] = Yraw[m].mean(0).tolist(); desc["sd"][s] = Yraw[m].std(0).tolist()
    rng = np.random.default_rng(0); half = rng.permutation(loss.shape[1]) % 2 == 0
    desc["split_half_loss"] = {}; desc["split_half_acc"] = {}; desc["pca"] = {}
    PCS = np.zeros((N, 3))
    for s in STEPS:
        m = steps == s
        desc["split_half_loss"][s] = float(np.corrcoef(loss[m][:, half].mean(1), loss[m][:, ~half].mean(1))[0, 1])
        desc["split_half_acc"][s] = float(np.corrcoef(ok[m][:, half].mean(1), ok[m][:, ~half].mean(1))[0, 1])
        Lc = loss[m] - loss[m].mean(0); U, S, Vt = np.linalg.svd(Lc, full_matrices=False)
        PCS[m] = U[:, :3] * S[:3]
        desc["pca"][s] = {"var_share": (S[:6] ** 2 / (S ** 2).sum()).tolist(),
                          "corr_with_targets": [[float(np.corrcoef(U[:, c], Yraw[m][:, j])[0, 1]) for j in range(len(TN))] for c in range(3)],
                          "loading_rms_by_group": [[float(np.sqrt((Vt[c][grp == g] ** 2).mean())) for g in GR] for c in range(3)]}
    # same seed at two step counts: correlation of the z-scored targets
    desc["twin_corr"] = {}
    for a in STEPS:
        for b in STEPS:
            if a >= b: continue
            n = min((steps == a).sum(), (steps == b).sum()); ia = np.where(steps == a)[0][:n]; ib = np.where(steps == b)[0][:n]
            desc["twin_corr"][f"{a},{b}"] = [float(np.corrcoef(Y[ia, j], Y[ib, j])[0, 1]) for j in range(len(TN))]
    B["desc"] = desc; RES["B"] = B; save()
    log("B targets:", TN)
    for s in STEPS: log(f"  steps {s}: mean acc {desc['mean'][s][1]:.4f} sd {desc['sd'][s][1]:.4f} | loss {desc['mean'][s][0]:.4f} sd {desc['sd'][s][0]:.4f} | split-half r loss {desc['split_half_loss'][s]:.3f} acc {desc['split_half_acc'][s]:.3f} | PCA var {np.round(desc['pca'][s]['var_share'][:3], 3).tolist()}")
    log("  twin corr of loss:", {k: round(v[0], 3) for k, v in desc["twin_corr"].items()})
    TN2 = TN + ["pc1", "pc2", "pc3"]; Y2 = np.concatenate([Y, zs(PCS)], 1)
    # --- features
    logsize = 0.5 * np.log(D.T)
    dose = np.zeros((N, M, 5)); cosown = np.zeros((N, M))
    for m in range(M):
        K = G["lin"][m]
        for c, s in enumerate(STEPS):
            j = np.where(steps == s)[0]; Kjj = K[np.ix_(j, j)]; n = len(j); gg = (Kjj.sum() - np.trace(Kjj)) / (n * (n - 1))
            tot = K[:, j].sum(1); cnt = np.full(N, n)
            same = seeds < n                                                                 # rows whose seed has a twin in class c
            tot[same] -= K[np.where(same)[0], j[seeds[same]]]; cnt[same] -= 1                  # leave the same seed out
            dose[:, m, c] = tot / cnt / gg
        own = np.searchsorted(STEPS, steps); cosown[:, m] = dose[np.arange(N), m, own]
    doseown = cosown.copy()
    gnorm = np.zeros((M, 5))
    for m in range(M):
        for c, s in enumerate(STEPS):
            j = np.where(steps == s)[0]; Kjj = G["lin"][m][np.ix_(j, j)]; gnorm[m, c] = (Kjj.sum() - np.trace(Kjj)) / (len(j) * (len(j) - 1))
    cosown = doseown * np.sqrt(gnorm[:, np.searchsorted(STEPS, steps)].T) / np.sqrt(D.T)       # <dW, g> / (|dW| |g|)
    B["dose_stats"] = {str(s): {"mean": float(doseown[steps == s].mean()), "sd_per_module": float(doseown[steps == s].std(0).mean()),
                                "cos_mean": float(cosown[steps == s].mean())} for s in STEPS}
    log("  dose of own G (mean, per-module sd across LoRAs, cosine):", B["dose_stats"])
    np.save(f"{OUT}/dose.npy", dose); np.save(f"{OUT}/gnorm.npy", gnorm)
    FE = {"size": feat_kernel(logsize), "dose": None, "dose5": None, "cos": None}
    def gcz(X):                                                                              # centre and scale within step count
        Z = X.copy()
        for s in STEPS:
            m = steps == s; Z[m] = (X[m] - X[m].mean(0)) / (X[m].std(0) + 1e-12)
        return Z
    FE["size"] = (lambda X: X @ X.T / X.shape[1])(gcz(logsize))
    FE["dose"] = (lambda X: X @ X.T / X.shape[1])(gcz(doseown))
    FE["dose5"] = (lambda X: X @ X.T / X.shape[1])(gcz(dose.reshape(N, -1)))
    FE["cos"] = (lambda X: X @ X.T / X.shape[1])(gcz(cosown))
    FE["dose_total"] = (lambda X: X @ X.T / X.shape[1])(gcz(doseown.mean(1, keepdims=True)))
    for kind in ("lin", "out", "in", "a"): FE[kind] = ksum(kind)
    FE["lin_raw"] = G["lin"].sum(0)
    # "apparent age": the step count the step predictor would give this LoRA (held-out seeds), minus its true one, in doublings.
    # Does a LoRA that looks older than it is to the step predictor also do arithmetic better?
    ylog = np.log2(steps)[:, None].astype(float); B["age"] = {}
    for kind in ("out", "lin", "a"):
        pa, _ = krr_cv(ksum(kind), ylog); age = pa[:, 0] - ylog[:, 0]; az = gcz(age[:, None])[:, 0]
        B["age"][kind] = {"sd_by_step": {str(s): float(age[steps == s].std()) for s in STEPS},
                          "corr_by_step": {tn: {str(s): float(np.corrcoef(age[steps == s], Y[steps == s, j])[0, 1]) for s in STEPS} for j, tn in enumerate(TN)},
                          "corr_pooled": {tn: float(np.corrcoef(az, Y[:, j])[0, 1]) for j, tn in enumerate(TN)}}
        FE["age_" + kind] = az[:, None] @ az[None, :]
        log(f"B apparent age from '{kind}': sd in doublings by step {dict((s, round(v, 3)) for s, v in B['age'][kind]['sd_by_step'].items())} | corr with loss by step "
            f"{dict((s, round(v, 3)) for s, v in B['age'][kind]['corr_by_step']['loss'].items())} | pooled: loss {B['age'][kind]['corr_pooled']['loss']:+.3f} acc {B['age'][kind]['corr_pooled']['acc']:+.3f}")
        np.save(f"{OUT}/age_{kind}.npy", age)
    FE["all"] = sum(FE[k] / np.trace(center(FE[k], np.arange(N), steps).cpu().numpy()) for k in ("size", "dose5", "cos", "lin", "out", "in"))
    B["fit"] = {}; B["fit_step"] = {}
    for fn, K in FE.items():
        p, lam = krr_cv(K, Y, groups=steps, ycenter_groups=steps)
        r = {}
        for j, tn in enumerate(TN):
            base = np.zeros(N)
            for f in range(5):
                for s in STEPS:
                    te = (fold == f) & (steps == s); base[te] = Y[(fold != f) & (steps == s), j].mean()
            r[tn] = {"r2": r2(Y[:, j], p[:, j], base), "r": float(np.corrcoef(Y[:, j] - base, p[:, j] - base)[0, 1]),
                     "r2_fold": [r2(Y[fold == f, j], p[fold == f, j], base[fold == f]) for f in range(5)],
                     "r2_step": {str(s): r2(Y[steps == s, j], p[steps == s, j], base[steps == s]) for s in STEPS}}
        B["fit"][fn] = r
        log(f"B pooled {fn:10s} R2: " + " ".join(f"{tn}={r[tn]['r2']:+.3f}" for tn in ["loss", "acc", "loss_add", "loss_sub_pos", "loss_sub_neg", "loss_mul", "loss_div"]))
        log(f"           by step (loss): " + " ".join(f"{s}:{r['loss']['r2_step'][str(s)]:+.3f}" for s in STEPS) + " | folds " + " ".join(f"{x:+.3f}" for x in r["loss"]["r2_fold"]))
        np.save(f"{OUT}/pred_{fn}.npy", p)
        # separate fits per step count (also for the PCA axes, which are defined per step count)
        B["fit_step"][fn] = {}
        for s in STEPS:
            idx = np.where(steps == s)[0]; p2, _ = krr_cv(K, Y2, idx=idx)
            B["fit_step"][fn][str(s)] = {tn: {"r2": r2(Y2[idx, j], p2[idx, j], fold_base(Y2[:, j], idx)),
                                               "r": float(np.corrcoef(Y2[idx, j], p2[idx, j])[0, 1])} for j, tn in enumerate(TN2)}
        log(f"           own-step fits (loss | acc | pc1): " + " ".join(f"{s}:{B['fit_step'][fn][str(s)]['loss']['r2']:+.3f}|{B['fit_step'][fn][str(s)]['acc']['r2']:+.3f}|{B['fit_step'][fn][str(s)]['pc1']['r2']:+.3f}" for s in STEPS))
        RES["B"] = B; save()
    # shuffled-target null for the best feature set (targets permuted across seeds within a step count)
    best = max(B["fit"], key=lambda k: B["fit"][k]["loss"]["r2"]); nulls = []
    for it in range(5):
        perm = np.arange(N)
        for s in STEPS:
            idx = np.where(steps == s)[0]; perm[idx] = rng.permutation(idx)
        p, _ = krr_cv(FE[best], Y[perm][:, :2], groups=steps, ycenter_groups=steps); nulls.append(r2(Y[perm, 0], p[:, 0], 0 * p[:, 0]))
    B["null"] = {"feature": best, "r2_loss": nulls}; log(f"B null (targets shuffled across seeds) with {best}: {np.round(nulls, 3).tolist()}")
    RES["B"] = B; save()
log("FIT DONE")
