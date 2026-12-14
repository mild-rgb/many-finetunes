"""Can a quadratic classifier tell a trained LoRA from noise, and what does it use?

classify_noise.py found that a linear classifier on the weight update dW only ever finds the mean LoRA. The reason is
that A stays close to its random init, so two LoRAs read from unrelated input directions and are about 2% alike as
vectors. This script uses features that ignore the input side.

Features, per module, for a sample dW = U S V^T (rank 16):
  out : dW dW^T  (out x out)  which output directions are written to, whatever the sign or the input side
  in  : dW^T dW  (in x in)    control, expected to carry nothing
  lin : dW itself             the old linear classifier, on the same samples
Each module's feature is scaled to unit Frobenius norm and the modules are concatenated, so every module has the same
say and overall size carries no information. A linear classifier on "out" is a quadratic classifier on dW:
f(dW) = sum_m tr(W_m dW_m dW_m^T) + b with symmetric W_m. It is fit in the dual, like classify_noise.py: the kernel
between two samples is ||M_i^T M_j||_F^2 with M = U S, which needs only 16x16 blocks. Numpy only, runs on CPU.

Samples (N of each, sample i matched to LoRA i):
  L : the N trained LoRAs
  S : step 1, spectrum-matched noise: the singular values of LoRA i, random subspaces on both sides
  R : step 2, output-rotated noise: B_i with its output space replaced by a random one, times a fresh init-style A
Tasks: L vs S ("spec"), L vs R ("rot"), R vs S ("ctrl": both are noise, so any accuracy here is a leak through the
shape of the spectrum, not through directions).

Step 3, mean removed: is the shared output structure more than the mean LoRA's own column space? Take the top k
output directions of the mean (or, second basis, of the pooled second moment mean_i dW_i dW_i^T), always estimated on
the other half of the LoRAs, project them out of every LoRA, and classify what is left against noise that lives in the
same remaining space with the same singular values. Repeated for k = 0..64.

Analysis of the classifier (L vs S, "out"): CV accuracy, learning curve, split-half stability, per layer and per module
type accuracy, how it weights the LoRAs; then per module the eigenvectors of W_m (the directions it reads), how much of
W_m lies in the mean's column space, how many shared output directions there are (eigenvalues of the pooled second
moment above the largest one of the noise), and, with --emb, the top directions read through the unembedding.

Usage: python classify_quadratic.py ADAPTER_DIR N OUT [--quick] [--emb=READOUT.npz]
  --quick: layers 0 and 23 only.  --emb: file from fetch_qwen_readout.py (embedding, final norm weight, token strings).
Writes OUT/{log.txt, results.json, kernels.npz, betas.npz, eig_top.npz}.
"""
import os, sys, json, re, struct, time, math
import numpy as np

D, N, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
QUICK = "--quick" in sys.argv
EMB = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--emb=")), None)
os.makedirs(OUT, exist_ok=True)
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
T0 = time.time()
R = {"N": N, "quick": QUICK}

# ================================================================ adapters (memory-mapped safetensors, no torch)
DT = {"F32": np.float32, "F16": np.float16, "F64": np.float64}
def open_st(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]; head = json.loads(f.read(n))
    mm = np.memmap(path, dtype=np.uint8, mode="r", offset=8 + n)
    return {k: (mm, v) for k, v in head.items() if k != "__metadata__"}
def tensor(ad, key):
    mm, v = ad[key]; a, b = v["data_offsets"]
    return np.array(mm[a:b]).view(DT[v["dtype"]]).reshape(v["shape"]).astype(np.float64)

cfg = json.load(open(f"{D}/lora_00/adapter_config.json")); SCALE = cfg["lora_alpha"] / cfg["r"]; RK = cfg["r"]
ads = [open_st(f"{D}/lora_{k:02d}/adapter_model.safetensors") for k in range(N)]
rx = re.compile(r"base_model\.model\.(.*)\.lora_A\.weight$")
ALLMODS = sorted(m.group(1) for k in ads[0] if (m := rx.match(k)))
MIDX = {m: i for i, m in enumerate(ALLMODS)}                       # stable index, used in the noise seeds
mods = [m for m in ALLMODS if not QUICK or ".layers.0." in m or ".layers.23." in m]
NM = len(mods)
layer_of = lambda m: int(re.search(r"layers\.(\d+)\.", m).group(1))
type_of = lambda m: m.split(".")[-1]
log(f"{N} LoRAs | {NM} modules | scale {SCALE} | rank {RK}")

# ================================================================ samples, one module at a time, in factor form
def thin_svd(Lf, Rf):
    """SVD of Lf @ Rf for stacks Lf [n, out, r], Rf [n, r, in]: U [n, out, r], s [n, r], V [n, in, r]."""
    Ql, Rl = np.linalg.qr(Lf); Qr, Rr = np.linalg.qr(Rf.transpose(0, 2, 1))
    u, s, vt = np.linalg.svd(Rl @ Rr.transpose(0, 2, 1))
    return Ql @ u, s, Qr @ vt.transpose(0, 2, 1)
def frames(rng, n, d):
    return np.linalg.qr(rng.standard_normal((n, d, RK)))[0]        # n random orthonormal r-frames in R^d
def samples(m, kinds="LSR"):
    """{kind: (U, s, V)}. Every noise sample is seeded by (kind, module), so a second pass rebuilds the same ones."""
    A = np.stack([tensor(ad, f"base_model.model.{m}.lora_A.weight") for ad in ads])             # [N, r, in]
    B = np.stack([tensor(ad, f"base_model.model.{m}.lora_B.weight") for ad in ads]) * SCALE     # [N, out, r]
    out, inn = B.shape[1], A.shape[2]; S = {"L": thin_svd(B, A), "AB": (A, B)}
    if "S" in kinds:
        rng = np.random.default_rng([1, MIDX[m]]); S["S"] = (frames(rng, N, out), S["L"][1], frames(rng, N, inn))
    if "R" in kinds:
        rng = np.random.default_rng([2, MIDX[m]])
        B2 = frames(rng, N, out) @ np.linalg.qr(B)[1]                                            # same B^T B, random output space
        A2 = rng.uniform(-1, 1, (N, RK, inn)) / math.sqrt(inn)                                   # PEFT's init for A
        S["R"] = thin_svd(B2, A2)
    return S
def rows(M):                                                        # [n, d, r] -> [n*r, d] float32
    return np.ascontiguousarray(M.transpose(0, 2, 1)).reshape(-1, M.shape[1]).astype(np.float32)
def blocksum(G1, G2):                                               # sum of products within the r x r blocks -> [n1, n2]
    return np.einsum("iajb,iajb->ij", G1, G2, dtype=np.float64)
def top_eig(Msym, k):
    w, e = np.linalg.eigh(Msym); o = np.argsort(w)[::-1][:k]; return w[o], e[:, o]
def mean_left(Mo, V, idx, k):
    """Top-k left singular vectors and values of the mean update over idx (dW_i = Mo_i V_i^T)."""
    out, inn = Mo.shape[1], V.shape[1]
    Dm = Mo[idx].transpose(1, 0, 2).reshape(out, -1) @ V[idx].transpose(1, 0, 2).reshape(inn, -1).T / len(idx)
    if out <= inn:
        w, e = top_eig(Dm @ Dm.T, k); return e, np.sqrt(w.clip(0))
    w, e = top_eig(Dm.T @ Dm, k); sv = np.sqrt(w.clip(1e-300)); return Dm @ e / sv, sv
def second_basis(Go4, Zo, q, idx, k):
    """Eigen-decomposition of C = mean_i phi_i over idx, phi_i = M_i M_i^T / q_i, from the Gram matrix of the M's.
    Returns the top-k eigenvectors [out, k] (None if k == 0) and all non-zero eigenvalues, largest first."""
    n = len(idx); sc = np.repeat(1 / np.sqrt(q[idx]), RK)
    G = Go4[idx][:, :, idx].reshape(n * RK, n * RK).astype(np.float64) * np.outer(sc, sc) / n
    if k == 0: return None, np.linalg.eigvalsh(G)[::-1].clip(0)
    w, e = np.linalg.eigh(G); o = np.argsort(w)[::-1]; w, e = w[o].clip(0), e[:, o]
    Z = Zo.reshape(-1, RK, Zo.shape[1])[idx].reshape(n * RK, -1).astype(np.float64) * sc[:, None] / math.sqrt(n)
    return Z.T @ e[:, :k] / np.sqrt(w[:k].clip(1e-300)), w

def window_test(A, B, te, trains, ridges=(0.01, 0.1, 1.0)):
    """Is each LoRA one shared full update G read through its own random A, i.e. B_i = G A_i^T?
    G is fit on the training LoRAs by ridge regression (dual form, so it also works when their A's do not span the
    input space) and B is predicted for held-out LoRAs from their A alone. Null: the same with A's of other LoRAs."""
    Ate = A[te].reshape(-1, A.shape[2]); Bte = B[te].transpose(1, 0, 2).reshape(B.shape[1], -1)   # [nte*r, in], [out, nte*r]
    sh = np.roll(np.arange(len(te)), 1); Ash = A[te][sh].reshape(-1, A.shape[2])
    res = {}
    for tr in trains:
        Atr = A[tr].reshape(-1, A.shape[2]); Btr = B[tr].transpose(1, 0, 2).reshape(B.shape[1], -1)
        w, e = np.linalg.eigh(Atr @ Atr.T); w = w.clip(0); Be = Btr @ e; Ce, Cs = e.T @ (Atr @ Ate.T), e.T @ (Atr @ Ash.T)
        keep = w > 1e-9 * w.max()
        cover = float(((Ce[keep] ** 2) / w[keep, None]).sum() / (Ate ** 2).sum())    # share of the test A's inside the training span
        best = None
        for rd in ridges:
            lam = rd * w.mean(); P, Pn = (Be / (w + lam)) @ Ce, (Be / (w + lam)) @ Cs
            r = {"ridge": rd, "r2": float(1 - ((Bte - P) ** 2).sum() / (Bte ** 2).sum()),
                 "cos": float((Bte * P).sum() / math.sqrt((Bte ** 2).sum() * (P ** 2).sum())),
                 "cos_null": float((Bte * Pn).sum() / math.sqrt((Bte ** 2).sum() * (Pn ** 2).sum()))}
            if best is None or r["r2"] > best["r2"]: best = r
        res[len(tr)] = {**best, "coverage": cover}
    return res

NB = 3 * N                                                          # base samples: L (0..N-1), S (N..2N-1), R (2N..3N-1)
Lidx, Sidx, Ridx = np.arange(N), N + np.arange(N), 2 * N + np.arange(N)
ev, od = Lidx[0::2], Lidx[1::2]
KMAX = 64
KS = [0, 1, 2, 4, 8, 16, 32, 64]
BASES = ("mean", "second")
OVK = (1, 4, 8, 16, 64)
WIN_NS = (10, 20, 40, 80)                                           # training-set sizes for the window test

log("phase 1: kernels, bases, mean-removed kernels")
Km = {kn: np.zeros((NM, NB, NB), np.float32) for kn in ("out", "in", "lin")}
lin_raw = np.zeros((N, N))
K3 = {b: {k: [np.zeros((2 * len(h), 2 * len(h))) for h in (ev, od)] for k in KS} for b in BASES}
st3 = {b: {k: np.zeros((NM, 2, 4)) for k in KS} for b in BASES}    # per module and half: energy kept, sim real, noise, cross
Um, Uc, R["modules"] = {}, {}, {}
offm = lambda K: float((K.sum() - np.trace(K)) / (len(K) * (len(K) - 1)))
for jm, m in enumerate(mods):
    t0 = time.time(); S = samples(m)
    U, s, V = [np.concatenate([S[c][i] for c in "LSR"]) for i in range(3)]
    out, inn = U.shape[1], V.shape[1]
    q, l = np.sqrt((s ** 4).sum(1)), np.sqrt((s ** 2).sum(1))       # norms of the quadratic and the linear feature
    Mo = U * s[:, None, :]
    Zo = rows(Mo); Go = (Zo @ Zo.T).reshape(NB, RK, NB, RK)
    Zv = rows(V); Gv = (Zv @ Zv.T).reshape(NB, RK, NB, RK)
    Km["out"][jm] = blocksum(Go, Go) / np.outer(q, q)
    raw = blocksum(Go, Gv); Km["lin"][jm] = raw / np.outer(l, l); lin_raw += raw[:N, :N]
    s32 = s.astype(np.float32); Gi = Gv * s32[:, :, None, None] * s32[None, None, :, :]
    Km["in"][jm] = blocksum(Gi, Gi) / np.outer(q, q)
    # input side: does the pooled second moment mean_i dW_i^T dW_i have directions above the noise?
    Mi = V * s[:, None, :]; Zi = rows(Mi)
    vc, lamLi = second_basis(Gi, Zi, q, Lidx, 4); _, lamSi = second_basis(Gi, Zi, q, Sidx, 0)
    vm = mean_left(Mi, U, Lidx, 4)[0]                               # the mean's top input directions
    in_stats = {"in_C_top1": float(lamLi[0] / lamLi.sum()), "in_C_noise_top1": float(lamSi[0] / lamSi.sum()),
                "in_shared_dims": int((lamLi > lamSi[0]).sum()),
                "in_shared_share": float((lamLi[lamLi > lamSi[0]] - lamSi[0]).sum() / lamLi.sum()),
                "in_top1_cos_mean_right1": float(abs(vc[:, 0] @ vm[:, 0]))}
    del Gi, Gv, Zv, Zi, Mi
    # extra (not one of steps 1-3): B_i predicted from A_i and the other LoRAs
    A_, B_ = S["AB"]; te = np.arange(0, N, 5); rest = np.setdiff1d(np.arange(N), te)
    win = window_test(A_, B_, te, [rest[:n] for n in WIN_NS if n <= len(rest)] + [rest]) if len(rest) >= 2 else {}
    bound = 1 / math.sqrt(inn)                   # PEFT init: uniform in (-bound, bound)
    a_stats = {"A_std_over_init": float(A_.std() / (bound / math.sqrt(3))), "A_frac_outside_init": float((np.abs(A_) > bound).mean())}
    del A_, B_
    # bases: the mean's top output directions and the pooled second moment's, on all LoRAs and on each half
    um, svm = mean_left(Mo, V, Lidx, KMAX); uc, lamL = second_basis(Go, Zo, q, Lidx, KMAX)
    _, lamS = second_basis(Go, Zo, q, Sidx, 0)
    Um[m], Uc[m] = um.astype(np.float32), uc.astype(np.float32)
    edge = lamS[0]
    R["modules"][m] = {
        **in_stats, **a_stats, "window": win,
        "out": out, "in": inn, "mean_sv2_top1": float(svm[0] ** 2 / (svm ** 2).sum()),
        "C_top1": float(lamL[0] / lamL.sum()), "C_pr": float(lamL.sum() ** 2 / (lamL ** 2).sum()),
        "C_noise_top1": float(lamS[0] / lamS.sum()), "C_noise_pr": float(lamS.sum() ** 2 / (lamS ** 2).sum()),
        "shared_dims": int((lamL > edge).sum()), "shared_share": float((lamL[lamL > edge] - edge).sum() / lamL.sum()),
        "C_eigs_top": (lamL[:KMAX] / lamL.sum()).tolist(), "C_noise_edge": float(edge / lamS.sum()),
        "mean_vs_second_overlap": {k: float(((um[:, :k].T @ uc[:, :k]) ** 2).sum() / k) for k in OVK},
        "sim": {kn: {"LL": offm(Km[kn][jm][:N, :N]), "SS": offm(Km[kn][jm][N:2 * N, N:2 * N]),
                     "RR": offm(Km[kn][jm][2 * N:, 2 * N:]), "LS": float(Km[kn][jm][:N, N:2 * N].mean())}
                for kn in Km}}
    # step 3: remove the top-k output directions (found on the other half), rebuild matched noise, kernel within the half
    for hi, (h, o) in enumerate(((ev, od), (od, ev))):
        nh = len(h); Mh = Mo[h]; e0 = (s[h] ** 2).sum(1)
        bases = {"mean": mean_left(Mo, V, o, KMAX)[0], "second": second_basis(Go, Zo, q, o, KMAX)[0]}
        Graw = np.random.default_rng([3, MIDX[m], hi]).standard_normal((nh, out, RK))
        for b in BASES:
            for k in KS:
                if k == 0 and b != BASES[0]:
                    K3[b][0][hi] += Kd; st3[b][0][jm, hi] = st3[BASES[0]][0][jm, hi]; continue   # k = 0 is the same for both
                Uk = bases[b][:, :k]
                Md = Mh - Uk @ (Uk.T @ Mh) if k else Mh
                lam = np.linalg.eigvalsh(Md.transpose(0, 2, 1) @ Md)[:, ::-1].clip(0)             # squared singular values left
                qd = np.sqrt((lam ** 2).sum(1)).clip(1e-300)
                F = np.linalg.qr(Graw - Uk @ (Uk.T @ Graw) if k else Graw)[0]                    # random frames outside Uk
                Z = rows(np.concatenate([Md, F * np.sqrt(lam)[:, None, :]]))
                G4 = (Z @ Z.T).reshape(2 * nh, RK, 2 * nh, RK); qq = np.r_[qd, qd]
                Kd = blocksum(G4, G4) / np.outer(qq, qq); K3[b][k][hi] += Kd
                st3[b][k][jm, hi] = [(lam.sum(1) / e0).mean(), offm(Kd[:nh, :nh]), offm(Kd[nh:, nh:]), Kd[:nh, nh:].mean()]
                if k == 0: K0 = Kd
            Kd = K0
    del Go, Zo
    if jm % 12 == 0 or jm == NM - 1:
        r = R["modules"][m]
        log(f"  {jm + 1:3d}/{NM} {m:40s} sim out {r['sim']['out']['LL']:.3f} (noise {r['sim']['out']['SS']:.4f}) "
            f"lin {r['sim']['lin']['LL']:.4f} in {r['sim']['in']['LL']:.4f} | shared dims out {r['shared_dims']} in {r['in_shared_dims']} | "
            f"window r2 {max(r['window'].items())[1]['r2'] if r['window'] else float('nan'):.3f} | "
            f"{time.time() - t0:.1f}s, total {(time.time() - T0) / 60:.1f} min")
R["checks"] = {}
if os.path.exists(f"{D}/gram.npz") and not QUICK:
    K0g = np.load(f"{D}/gram.npz")["K"][:N, :N]
    R["checks"]["lin_vs_train_many_gram_rel_err"] = float(np.abs(lin_raw - K0g).max() / np.abs(K0g).max())
    log(f"linear Gram vs train_many gram.npz: max rel err {R['checks']['lin_vs_train_many_gram_rel_err']:.2e}")
np.savez_compressed(f"{OUT}/kernels.npz", mods=np.array(mods), N=N, order=np.array(["L", "S", "R"]),
                    **{f"K_{kn}": (Km[kn].astype(np.float64).sum(0) / NM).astype(np.float32) for kn in Km},
                    **{f"type_{kn}_{t}": Km[kn][[j for j, m in enumerate(mods) if type_of(m) == t]].mean(0)
                       for kn in Km for t in sorted({type_of(m) for m in mods})},
                    **{f"layer_{kn}_{l:02d}": Km[kn][[j for j, m in enumerate(mods) if layer_of(m) == l]].mean(0)
                       for kn in Km for l in sorted({layer_of(m) for m in mods})})

# ================================================================ dual logistic regression (Newton, numpy)
def fit(K, y, lam, iters=200):
    """min over (a, b) of mean log(1 + exp(-y f)) + lam/2 a^T K a, with f = K a + b. The direction is w = sum a_s phi_s."""
    n = len(y); a = np.zeros(n); b = 0.0
    def loss(a, b):
        return float(np.logaddexp(0, -y * (K @ a + b)).mean() + 0.5 * lam * a @ K @ a)
    L = loss(a, b)
    for _ in range(iters):
        p = np.exp(-np.logaddexp(0, y * (K @ a + b))); g = -y * p / n; h = p * (1 - p) / n
        ra, rb = g + lam * a, g.sum()                                # gradient is (K ra, rb)
        if np.abs(K @ ra).max() < 1e-11 and abs(rb) < 1e-11: break
        J = np.empty((n + 1, n + 1)); J[:n, :n] = h[:, None] * K + lam * np.eye(n); J[:n, n] = h; J[n, :n] = h @ K; J[n, n] = h.sum()
        d = np.linalg.lstsq(J, -np.r_[ra, rb], rcond=None)[0]; t = 1.0
        while t > 1e-10 and loss(a + t * d[:n], b + t * d[n]) > L: t /= 2
        if t <= 1e-10: break
        a, b = a + t * d[:n], b + t * d[n]; L = loss(a, b)
    return a, b
def auc(f, y):
    p, n = f[y > 0], f[y < 0]
    return float((p[:, None] > n[None]).mean() + 0.5 * (p[:, None] == n[None]).mean())
def scores(f, y):
    return {"acc": float(((f > 0) == (y > 0)).mean()), "auc": auc(f, y), "logloss": float(np.logaddexp(0, -y * f).mean())}
def spearman(a, b):
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b)); return float(np.corrcoef(ra, rb)[0, 1])

# A task is a list of pairs (positive sample, its matched noise sample), as indices into a kernel.
# A pair is never split between train and test, because the noise sample shares its LoRA's singular values.
def sub(Kb, pos, neg, a=None, b=None):
    """Kernel rows a x columns b over the samples [pos, neg] of the chosen pairs."""
    ia = np.r_[pos, neg] if a is None else np.r_[pos[a], neg[a]]
    ib = np.r_[pos, neg] if b is None else np.r_[pos[b], neg[b]]
    return Kb[np.ix_(ia, ib)]
def yv(n): return np.r_[np.ones(n), -np.ones(n)]
def cv(Kb, pos, neg, lam, k=5, seed=0):
    n = len(pos); fold = np.random.default_rng(seed).permutation(n) % k; f = np.zeros(2 * n)
    for qf in range(k):
        tr, te = np.where(fold != qf)[0], np.where(fold == qf)[0]
        a, b = fit(sub(Kb, pos, neg, tr, tr), yv(len(tr)), lam)
        f[np.r_[te, n + te]] = sub(Kb, pos, neg, te, tr) @ a + b
    return scores(f, yv(n))
def curve(Kb, pos, neg, lam, ns, draws=20, seed=1):
    rng = np.random.default_rng(seed); n = len(pos); res = {}
    for nt in ns:
        if nt >= n: continue
        accs, aucs = [], []
        for _ in range(draws):
            tr = rng.choice(n, nt, replace=False); te = np.setdiff1d(np.arange(n), tr)
            a, b = fit(sub(Kb, pos, neg, tr, tr), yv(nt), lam)
            sc = scores(sub(Kb, pos, neg, te, tr) @ a + b, yv(len(te))); accs.append(sc["acc"]); aucs.append(sc["auc"])
        res[nt] = {"acc": float(np.mean(accs)), "acc_min": float(np.min(accs)), "auc": float(np.mean(aucs))}
    return res

# ================================================================ phase 2: classifiers on steps 1 and 2
log("phase 2: classifiers")
LAMS = [1e-3, 1e-2, 1e-1, 1.0, 10.0]
NS = [1, 2, 4, 8, 16, 32, 64]
Kn = {kn: Km[kn].astype(np.float64).sum(0) / NM for kn in Km}       # self-products are 1
layers, types = sorted({layer_of(m) for m in mods}), sorted({type_of(m) for m in mods})
Kgrp = {kn: {**{f"L{l}": Km[kn][[j for j, m in enumerate(mods) if layer_of(m) == l]].astype(np.float64).mean(0) for l in layers},
             **{t: Km[kn][[j for j, m in enumerate(mods) if type_of(m) == t]].astype(np.float64).mean(0) for t in types}}
        for kn in Km}
vals = [json.loads(x) for x in open(f"{D}/val.jsonl")] if os.path.exists(f"{D}/val.jsonl") else []
vacc = np.array([v["val_acc"] for v in sorted(vals, key=lambda v: v["lora"])][:N]) if len(vals) >= N else None
TASKS = {"spec": (Lidx, Sidx), "rot": (Lidx, Ridx), "ctrl": (Ridx, Sidx)}
def ip(b1, b2, Kb): return float(b1 @ Kb @ b2)
def cosb(b1, b2, Kb): return ip(b1, b2, Kb) / math.sqrt(ip(b1, b1, Kb) * ip(b2, b2, Kb))
def beta_of(a, pos, neg):
    be = np.zeros(NB); np.add.at(be, np.r_[pos, neg], a); return be
BETAS, R["tasks"] = {}, {}
for tn, (pos, neg) in TASKS.items():
    for kn in ("out", "in", "lin"):
        if tn == "ctrl" and kn != "out": continue
        t0 = time.time(); Kb = Kn[kn]; n = len(pos); y = yv(n); r = {}
        r["cv"] = {lam: cv(Kb, pos, neg, lam) for lam in LAMS}
        lam = min(LAMS, key=lambda x: r["cv"][x]["logloss"]); r["lambda"] = lam
        r["curve"] = curve(Kb, pos, neg, lam, NS)
        Kt = sub(Kb, pos, neg); a, b = fit(Kt, y, lam); f = Kt @ a + b; beta = beta_of(a, pos, neg)
        r["train_acc"] = float(((f > 0) == (y > 0)).mean())
        r["margin"] = {"pos_mean": float(f[:n].mean()), "pos_min": float(f[:n].min()), "neg_mean": float(f[n:].mean()), "neg_max": float(f[n:].max())}
        hb = []
        for h in (np.arange(0, n, 2), np.arange(1, n, 2)):          # two fits that share no sample
            ah, _ = fit(sub(Kb, pos, neg, h, h), yv(len(h)), lam); hb.append(beta_of(ah, pos[h], neg[h]))
        r["split_half_cos"] = cosb(hb[0], hb[1], Kb)
        cd = np.zeros(NB); cd[pos] += 1 / n; cd[neg] -= 1 / n
        r["cos_with_centroid_diff"] = cosb(beta, cd, Kb)
        bp = np.zeros(NB); bp[pos] = beta[pos]
        r["share_from_positives"] = ip(bp, bp, Kb) / ip(beta, beta, Kb)
        al = beta[pos] * n
        r["pos_weights"] = {"mean": float(al.mean()), "cv": float(al.std() / abs(al.mean())), "min": float(al.min()),
                            "max": float(al.max()), "frac_negative": float((al < 0).mean())}
        if vacc is not None and tn != "ctrl":
            r["pos_weights"]["spearman_with_val_acc"] = spearman(al, vacc)
            cen = (Kb[np.ix_(pos, pos)].sum(1) - 1) / (n - 1)       # how close each LoRA is to all the others
            r["closeness_spearman_with_val_acc"] = spearman(cen, vacc)
        Hn = np.eye(2 * n) - 1 / (2 * n); w_, v_ = np.linalg.eigh(Hn @ Kt @ Hn); o = np.argsort(w_)[::-1]; w_, v_ = w_[o], v_[:, o]
        r["kpca"] = []
        for k in range(5):
            sc = math.sqrt(max(w_[k], 0)) * v_[:, k]; p_, n_ = sc[:n], sc[n:]
            r["kpca"].append({"var_share": float(w_[k] / w_[w_ > 0].sum()),
                              "dprime": float((p_.mean() - n_.mean()) / math.sqrt(0.5 * (p_.var() + n_.var()) + 1e-30)),
                              "cos_w": float(a @ Kt @ (Hn @ v_[:, k]) / math.sqrt(max(w_[k], 1e-30) * (a @ Kt @ a)))})
        r["groups"] = {g: {"w_share": ip(beta, beta, Kg) * (len([m for m in mods if (f"L{layer_of(m)}" == g or type_of(m) == g)]) / NM) / ip(beta, beta, Kb),
                           "sim_pos": offm(Kg[np.ix_(pos, pos)]), "sim_neg": offm(Kg[np.ix_(neg, neg)]),
                           "curve": curve(Kg, pos, neg, lam, [1, 4], draws=10)} for g, Kg in Kgrp[kn].items()}
        R["tasks"][f"{tn}/{kn}"] = r; BETAS[f"{tn}/{kn}"] = beta
        c1 = r["curve"].get(1, {}).get("acc", float("nan"))
        log(f"{tn:4s} {kn:3s} lam {lam:g} | CV acc {r['cv'][lam]['acc']:.3f} auc {r['cv'][lam]['auc']:.3f} | 1-shot acc {c1:.3f} | "
            f"pair sim pos {offm(Kb[np.ix_(pos, pos)]):.4f} neg {offm(Kb[np.ix_(neg, neg)]):.4f} cross {Kb[np.ix_(pos, neg)].mean():.4f} | "
            f"split-half cos {r['split_half_cos']:.3f} | cos(w, centroid diff) {r['cos_with_centroid_diff']:.4f} | {time.time() - t0:.0f}s")
np.savez(f"{OUT}/betas.npz", **{k.replace("/", "_"): v for k, v in BETAS.items()})
json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)

# ================================================================ phase 3: mean removed
log("phase 3: mean removed (top-k output directions from the other half projected out)")
R["deflate"] = {b: {} for b in BASES}
for b in BASES:
    for k in KS:
        hs = []
        for hi, h in enumerate((ev, od)):
            nh = len(h); Kb = K3[b][k][hi] / NM; pos, neg = np.arange(nh), nh + np.arange(nh)
            cvs = {lam: cv(Kb, pos, neg, lam) for lam in LAMS}; lam = min(LAMS, key=lambda x: cvs[x]["logloss"])
            st = st3[b][k][:, hi]
            hs.append({"lambda": lam, "cv_acc": cvs[lam]["acc"], "cv_auc": cvs[lam]["auc"],
                       "curve": curve(Kb, pos, neg, lam, [1, 2, 4, 8, 16, 32]),
                       "energy_kept": float(st[:, 0].mean()), "sim_real": offm(Kb[:nh, :nh]), "sim_noise": offm(Kb[nh:, nh:]),
                       "sim_cross": float(Kb[:nh, nh:].mean())})
        avg = lambda key: float(np.mean([x[key] for x in hs]))
        r = {key: avg(key) for key in ("cv_acc", "cv_auc", "energy_kept", "sim_real", "sim_noise", "sim_cross")}
        r["curve"] = {nt: float(np.mean([x["curve"][nt]["acc"] for x in hs])) for nt in hs[0]["curve"]}
        st = st3[b][k].mean(1)                                       # [modules, 4], averaged over the two halves
        r["by_type"] = {t: {"energy_kept": float(st[[j for j, m in enumerate(mods) if type_of(m) == t], 0].mean()),
                            "sim_real": float(st[[j for j, m in enumerate(mods) if type_of(m) == t], 1].mean()),
                            "sim_noise": float(st[[j for j, m in enumerate(mods) if type_of(m) == t], 2].mean())} for t in types}
        r["by_layer"] = {l: {"sim_real": float(st[[j for j, m in enumerate(mods) if layer_of(m) == l], 1].mean()),
                             "sim_noise": float(st[[j for j, m in enumerate(mods) if layer_of(m) == l], 2].mean())} for l in layers}
        r["halves"] = hs; R["deflate"][b][k] = r
        log(f"  {b:6s} k {k:2d} | energy kept {r['energy_kept']:.3f} | pair sim real {r['sim_real']:.4f} noise {r['sim_noise']:.4f} | "
            f"CV acc {r['cv_acc']:.3f} auc {r['cv_auc']:.3f} | 1-shot {r['curve'][1]:.3f} 4-shot {r['curve'][4]:.3f}")
json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)

# ================================================================ phase 4: what the classifier reads, per module
log("phase 4: eigenvectors of the classifier (L vs S, output side)")
beta = BETAS["spec/out"]; R["w"] = {}; EIG = {}
for jm, m in enumerate(mods):
    S = samples(m, "LS"); U, s = np.concatenate([S[c][0] for c in "LS"]), np.concatenate([S[c][1] for c in "LS"])
    out = U.shape[1]; q = np.sqrt((s ** 4).sum(1))
    Z = rows(U * s[:, None, :]).astype(np.float64); c = np.repeat(beta[:2 * N] / q, RK)
    W = Z.T @ (c[:, None] * Z)                                       # sum_s beta_s phi_s, symmetric out x out
    w, e = np.linalg.eigh(W); tot = (w ** 2).sum(); o = np.argsort(w)[::-1]; w, e = w[o], e[:, o]
    um, uc = Um[m].astype(np.float64), Uc[m].astype(np.float64); p2 = np.sort(w ** 2)[::-1] / tot
    R["w"][m] = {
        "energy": float(tot), "pos_share": float((w[w > 0] ** 2).sum() / tot), "top1": float(w[0] ** 2 / tot),
        "k50": int(np.searchsorted(np.cumsum(p2), 0.5) + 1), "k90": int(np.searchsorted(np.cumsum(p2), 0.9) + 1),
        "top8_overlap_mean": float(((e[:, :8].T @ um[:, :8]) ** 2).sum() / 8),
        "top8_overlap_second": float(((e[:, :8].T @ uc[:, :8]) ** 2).sum() / 8),
        "top1_cos_mean_top1": float(abs(e[:, 0] @ um[:, 0])),
        "share_in_mean_span": {k: float(((um[:, :k].T @ W @ um[:, :k]) ** 2).sum() / tot) for k in OVK},
        "share_in_second_span": {k: float(((uc[:, :k].T @ W @ uc[:, :k]) ** 2).sum() / tot) for k in OVK}}
    EIG[f"{m}|vec"] = e[:, :8].astype(np.float32); EIG[f"{m}|val"] = w[:8]; EIG[f"{m}|mean"] = um[:, :4].astype(np.float32)
med = lambda f, sel=lambda m: True: float(np.median([f(R["w"][m]) for m in mods if sel(m)]))
log(f"  median over modules: positive share of W {med(lambda r: r['pos_share']):.3f} | top-1 direction {med(lambda r: r['top1']):.3f} | "
    f"k50 {med(lambda r: r['k50']):.0f} k90 {med(lambda r: r['k90']):.0f} | top-8 overlap with mean {med(lambda r: r['top8_overlap_mean']):.3f} "
    f"with second moment {med(lambda r: r['top8_overlap_second']):.3f}")
log("  share of W inside the mean's top-k output directions: " +
    " ".join(f"k{k} {med(lambda r: r['share_in_mean_span'][k]):.3f}" for k in OVK))
np.savez_compressed(f"{OUT}/eig_top.npz", **EIG)

# ================================================================ phase 5: read the top directions through the unembedding
if EMB:
    log("phase 5: token readout (a direction and its negative are the same feature, so both ends are shown)")
    z = np.load(EMB, allow_pickle=True); emb, normw, toks = z["emb"].astype(np.float32), z["normw"].astype(np.float32), z["toks"]
    def ends(u, k=8):
        lg = emb @ (normw * u.astype(np.float32)); o = np.argsort(lg)
        return [str(toks[i]) for i in o[::-1][:k]], [str(toks[i]) for i in o[:k]]
    R["tokens"] = {}
    for m in mods:
        if type_of(m) not in ("down_proj", "o_proj") or layer_of(m) < max(layers) - 3: continue
        R["tokens"][m] = {"classifier": [dict(zip(("eig", "end_a", "end_b"), (float(EIG[f"{m}|val"][k]), *ends(EIG[f"{m}|vec"][:, k])))) for k in range(4)],
                          "mean": [dict(zip(("end_a", "end_b"), ends(EIG[f"{m}|mean"][:, k]))) for k in range(2)]}
        t = R["tokens"][m]
        log(f"  {m}\n     classifier dir 1: {t['classifier'][0]['end_a'][:6]} | {t['classifier'][0]['end_b'][:6]}"
            f"\n     classifier dir 2: {t['classifier'][1]['end_a'][:6]} | {t['classifier'][1]['end_b'][:6]}"
            f"\n     mean dir 1      : {t['mean'][0]['end_a'][:6]} | {t['mean'][0]['end_b'][:6]}")
json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)
log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")
