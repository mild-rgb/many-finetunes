"""How many LoRAs must be averaged to reach a given cosine similarity to the shared update G? (25-step vs 50-step LoRAs)

Every LoRA update is the shared part plus a part of its own:  dW_i = g + e_i,  with g = E[dW] (in the window picture
g = G E[A^T A] = (r / 3 in) G, so g and G point the same way in every module). Everything about averaging then follows
from the Gram matrix K[i, j] = <dW_i, dW_j>:
    |g|^2 = S = mean off-diagonal entry,   |g|^2 + |e|^2 = E = mean diagonal entry,   rho = (E - S) / S
    cos(mean of n LoRAs, g) = 1 / sqrt(1 + rho / n)        ->  n for cosine c is  rho c^2 / (1 - c^2)   (4.26 rho for 0.9)
This script (torch, one GPU) writes what is needed to check that and to compare with a smarter estimator:
  gram_modules.npz : K per module for the 25-step set, the 50-step set, and between the two sets
  ridge.npz        : the window fit G_hat = Bs (As As^T + lam)^-1 As from n LoRAs (trained A, several lam), scored
                     (a) against the shared update of the LoRAs it did not see:  num = <G_hat, sum_{j not in S} dW_j>
                     (b) against a second fit from n other LoRAs (split half):   cross = <G_hat(S), G_hat(S')>
                     together with |G_hat|^2, so that cosines can be formed (and noise-corrected) offline.
  meta.json        : module names, shapes, the LoRA subsets, the ridge strengths, and the reproduction check.
summarize_g_curve.py turns these into tables and plots.

Usage: python g_curve.py DIR25 N25 DIR50 N50 OUT [REPRO50_DIR]
  REPRO50_DIR: a few LoRAs retrained at 50 steps on this machine with the same seeds, compared with DIR50 to confirm
  that the training setup is reproduced (same A init, similar update).
"""
import os, sys, json, re, time
import numpy as np, torch
from safetensors.torch import load_file

D25, N25, D50, N50, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3], int(sys.argv[4]), sys.argv[5]
REPRO = sys.argv[6] if len(sys.argv) > 6 else None
os.makedirs(OUT, exist_ok=True)
dev, F64 = "cuda", torch.float64
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
T0 = time.time()
mins = lambda: f"{(time.time() - T0) / 60:.1f} min"

cfg = json.load(open(f"{D50}/lora_00/adapter_config.json")); SCALE = cfg["lora_alpha"] / cfg["r"]; RK = cfg["r"]
ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
ad0 = load_file(f"{D50}/lora_00/adapter_model.safetensors")
NL = 1 + max(int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in ad0)
mods = [f"model.layers.{L}.{t}" for L in range(NL) for t in ORDER]
NM = len(mods)
LAMS = [1e-4, 1e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 3.0, 10.0, 1e3]      # times 1/3, the mean diagonal of A A^T at init

def load_set(D, ks):
    A = {m: None for m in mods}; B = {m: None for m in mods}
    for i, k in enumerate(ks):
        ad = load_file(f"{D}/lora_{k:02d}/adapter_model.safetensors")
        for m in mods:
            a, b = ad[f"base_model.model.{m}.lora_A.weight"].float(), ad[f"base_model.model.{m}.lora_B.weight"].float()
            if A[m] is None: A[m] = torch.empty(len(ks), *a.shape); B[m] = torch.empty(len(ks), *b.shape)
            A[m][i] = a; B[m][i] = b
    return A, B

def gram(A1, B1, A2, B2):
    """[N1, N2] inner products <B1_i A1_i, B2_j A2_j> without forming any update."""
    AA = torch.einsum("ird,jsd->ijrs", A1, A2); BB = torch.einsum("ior,jos->ijrs", B1, B2)
    return (AA * BB).sum((2, 3))

stackA = lambda X: X.reshape(-1, X.shape[2])                              # [n, r, in]  -> [n r, in]
stackB = lambda X: X.permute(1, 0, 2).reshape(X.shape[1], -1)             # [n, out, r] -> [out, n r], same column order

def subsets(N, NS, seed):
    """Per n: a list of draws. A draw is (S, S' or None): S' is a disjoint second set of the same size when 2n <= N."""
    rng = np.random.default_rng(seed); out = {}
    for n in NS:
        pairs = 2 if n <= 32 else 1
        out[n] = []
        for _ in range(pairs):
            p = rng.permutation(N)
            out[n].append((p[:n].tolist(), p[n:2 * n].tolist() if 2 * n <= N else None))
    return out

def fit(A, B, S):
    """Eigen-form of the window fit from LoRAs S: G_hat(lam) = P diag(1 / (e + lam)) Q."""
    As, Bs = stackA(A[S]), stackB(B[S])
    e, V = torch.linalg.eigh(As @ As.T)
    return Bs @ V, V.T @ As, e.clamp_min(0)

def ridge_module(A, B, SUB, K):
    """num, gg, s2 (shape [n index, draw, lam] or [n index, draw]) and cross [n index, pair, lam] for one module."""
    N = A.shape[0]; lam = torch.tensor(LAMS, dtype=F64, device=dev) / 3
    NS = list(SUB); nd = max(2 * len(v) for v in SUB.values())
    num = np.full((len(NS), nd, len(LAMS)), np.nan); gg = num.copy(); s2 = np.full((len(NS), nd), np.nan)
    cross = np.full((len(NS), nd // 2, len(LAMS)), np.nan)
    for a, n in enumerate(NS):
        for p, (S1, S2) in enumerate(SUB[n]):
            fits = []
            for q, S in enumerate([S1, S2]):
                if S is None: continue
                P, Q, e = fit(A, B, S); fits.append((P, Q, e))
                rest = sorted(set(range(N)) - set(S))                       # the LoRAs this fit did not see
                t = ((P.T @ stackB(B[rest])) * (Q @ stackA(A[rest]).T)).sum(1)            # diag(P^T M_rest Q^T)
                D = 1 / (e[None] + lam[:, None])                                         # [lam, n r]
                num[a, 2 * p + q] = (D @ t).cpu().numpy() / len(rest)
                gg[a, 2 * p + q] = ((D ** 2) @ (e * (P ** 2).sum(0))).cpu().numpy()
                Kr = K[rest][:, rest]
                s2[a, 2 * p + q] = ((Kr.sum() - Kr.trace()) / (len(rest) * (len(rest) - 1))).item()   # |g|^2 from the rest
            if len(fits) == 2:
                (P1, Q1, e1), (P2, Q2, e2) = fits
                X = (P1.T @ P2) * (Q1 @ Q2.T)
                D1, D2 = 1 / (e1[None] + lam[:, None]), 1 / (e2[None] + lam[:, None])
                cross[a, p] = ((D1 @ X) * D2).sum(1).cpu().numpy()
    return num, gg, s2, cross

SETS = {"s25": (D25, N25, [1, 2, 4, 8, 16, 32, 64, 96]), "s50": (D50, N50, [1, 2, 4, 8, 16, 32, 64, 95, 128, 158])}
SETS = {k: (D, N, [n for n in NS if n <= max(N // 2, N - 30)]) for k, (D, N, NS) in SETS.items()}
meta = {"mods": mods, "lams": LAMS, "scale": SCALE, "rank": RK, "sets": {}, "shapes": {}}
AB = {}
for name, (D, N, NS) in SETS.items():
    AB[name] = load_set(D, range(N)); log(f"{name}: {N} adapters loaded from {D}, {mins()}")
    meta["sets"][name] = {"dir": D, "N": N, "NS": NS, "subsets": {str(n): v for n, v in subsets(N, NS, 0).items()}}

grams = {}
rid = {}
for name, (D, N, NS) in SETS.items():
    A_all, B_all = AB[name]; SUB = {int(n): v for n, v in meta["sets"][name]["subsets"].items()}
    Ks = np.zeros((NM, N, N), dtype=np.float32); out = []
    for j, m in enumerate(mods):
        A, B = A_all[m].to(dev, F64), B_all[m].to(dev, F64) * SCALE
        meta["shapes"][m] = [B.shape[1], A.shape[2]]
        K = gram(A, B, A, B); Ks[j] = K.float().cpu().numpy()
        out.append(ridge_module(A, B, SUB, K))
        if j % 24 == 0: log(f"{name} module {j}/{NM} {m}, {mins()}")
        del A, B, K; torch.cuda.empty_cache()
    grams[f"K_{name}"] = Ks
    for i, key in enumerate(["num", "gg", "s2", "cross"]): rid[f"{key}_{name}"] = np.stack([o[i] for o in out])
    log(f"{name}: Gram and window fits done, {mins()}")

# between the two sets (same seed = same A init)
Kx = np.zeros((NM, N25, N50), dtype=np.float32)
for j, m in enumerate(mods):
    Kx[j] = gram(AB["s25"][0][m].to(dev, F64), AB["s25"][1][m].to(dev, F64) * SCALE,
                 AB["s50"][0][m].to(dev, F64), AB["s50"][1][m].to(dev, F64) * SCALE).float().cpu().numpy()
grams["K_x"] = Kx
log(f"cross Gram done, {mins()}")

# reproduction check: LoRAs retrained here at 50 steps against the originals with the same seed
if REPRO and os.path.isdir(REPRO):
    ks = sorted(int(d.split("_")[1]) for d in os.listdir(REPRO) if d.startswith("lora_"))
    Ar, Br = load_set(REPRO, ks); rep = {"seeds": ks, "cos_dW": [], "cos_A": [], "cos_A_other_seed": []}
    for i, k in enumerate(ks):
        num = n1 = n2 = aa = a1 = a2 = ao = 0.0
        for m in mods:
            A1, B1 = Ar[m][i:i + 1].to(dev, F64), Br[m][i:i + 1].to(dev, F64)
            A2, B2 = AB["s50"][0][m][k:k + 1].to(dev, F64), AB["s50"][1][m][k:k + 1].to(dev, F64)
            A3 = AB["s50"][0][m][k + 1:k + 2].to(dev, F64)
            num += gram(A1, B1, A2, B2).item(); n1 += gram(A1, B1, A1, B1).item(); n2 += gram(A2, B2, A2, B2).item()
            aa += (A1 * A2).sum().item(); a1 += (A1 * A1).sum().item(); a2 += (A2 * A2).sum().item(); ao += (A1 * A3).sum().item()
        rep["cos_dW"].append(num / (n1 * n2) ** 0.5); rep["cos_A"].append(aa / (a1 * a2) ** 0.5); rep["cos_A_other_seed"].append(ao / (a1 * a2) ** 0.5)
    meta["repro50"] = rep; log(f"reproduction of the 50-step LoRAs: {rep}")

np.savez_compressed(f"{OUT}/gram_modules.npz", **grams)
np.savez_compressed(f"{OUT}/ridge.npz", **rid)
json.dump(meta, open(f"{OUT}/meta.json", "w"))
log(f"ALL DONE {mins()}")
