"""Shrinking-mean size curve for N LoRAs, from their Gram matrix (train_many.py -> gram.npz).

Same equations and plot style as many_loras/further-experiments/hf_groups (curves.py, plot.py, figure 1):
each update dW_i = M + noise_i, noise independent. E = mean |dW_i|^2, S = |M|^2 estimated as the mean of
<dW_i, dW_j> over pairs i != j, rho = (E - S) / S. The mean of n updates has

    size / size of one update = sqrt(S/E + (1 - S/E)/n)        -> floor sqrt(S/E), the "shared part"

Measured: for every n = 1..N, the size of the mean of random subsets of n LoRAs (whole model as one vector),
|mean|^2 = sum(K[sub, sub]) / n^2, divided by sqrt(E). NOTE (as curves.py says): with S taken from all pairs, the
AVERAGE over random subsets matches the formula by algebra; the spread over subsets and the two checks below are
what can fail:
  halves     S, E, rho from LoRAs 0..N/2-1 only -> predicted size of the mean of the other half, vs measured.
  few        S, E, rho from n0 random LoRAs only -> predicted size of the mean of all the others (out of sample).
  pairs      cosine of every pair of LoRAs: shared noise would show as pairs (e.g. neighbouring seeds) more alike
             than the rest.
  disjoint   cosine between the means of two separate groups of n, against S / (S + (E-S)/n).
  (The averaged sign-flip ratio was dropped: averaged over random subsets and signs it is ~1 by algebra.)

Usage: python analyze_many.py RUN_DIR      (reads RUN_DIR/gram.npz, RUN_DIR/val.jsonl; writes fig + summary.json)
"""
import json, os, sys, itertools
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

D = sys.argv[1]
z = np.load(f"{D}/gram.npz")
K = z["K"]; N = len(K)
rng = np.random.default_rng(20261209)
INK, INK2, GRID, BLUE, ORANGE = "#191919", "#666666", "#e6e6e6", "#257de0", "#f47230"


def ESrho(K):
    n = len(K); E = np.trace(K) / n; S = (K.sum() - np.trace(K)) / (n * (n - 1))
    return E, S, (E - S) / S


E, S, rho = ESrho(K)
f = lambda n: np.sqrt(S / E + (1 - S / E) / n)

# ---- random subsets, n = 1..N ----
rows = []
for n in range(1, N + 1):
    if n in (1, N - 1, N) or n == 2:
        subs = [list(c) for c in itertools.combinations(range(N), n)] if n <= 2 or n >= N - 1 else None
    else:
        subs = None
    if subs is None:
        subs = [rng.choice(N, n, replace=False) for _ in range(200)]
    sz = np.array([np.sqrt(K[np.ix_(s, s)].sum() / n ** 2 / E) for s in subs])
    rows.append({"n": n, "subsets": len(subs), "size": float(sz.mean()), "p10": float(np.percentile(sz, 10)),
                 "p90": float(np.percentile(sz, 90)), "formula": float(f(n))})

# ---- halves check: S, E from first half only, predict the other half's mean ----
h = N // 2
E1, S1, rho1 = ESrho(K[:h, :h])
pred = np.sqrt(S1 + (E1 - S1) / (N - h)); meas = np.sqrt(K[h:, h:].sum() / (N - h) ** 2)
halves = {"rho_first_half": float(rho1), "pred_size_second_half_mean": float(pred), "measured": float(meas),
          "measured_over_pred": float(meas / pred)}

# ---- few: S, E from n0 LoRAs only -> predicted size of the mean of ALL the others (out of sample) ----
few = {}
for n0 in (4, 8, 16, 32):
    if n0 > N // 2: break
    rat, rr = [], []
    for _ in range(300):
        a = rng.choice(N, n0, replace=False); b = np.setdiff1d(np.arange(N), a)
        E0, S0, r0 = ESrho(K[np.ix_(a, a)])
        if S0 <= 0: continue
        rat.append(np.sqrt(K[np.ix_(b, b)].sum() / len(b) ** 2) / np.sqrt(S0 + (E0 - S0) / len(b))); rr.append(r0)
    few[n0] = {"measured_over_predicted_p10_50_90": [float(v) for v in np.percentile(rat, [10, 50, 90])],
               "rho_estimate_p10_50_90": [float(v) for v in np.percentile(rr, [10, 50, 90])], "draws": len(rat)}

# ---- pairs: is any pair of LoRAs more alike than the rest? (shared noise would show here) ----
d = np.sqrt(np.diag(K)); C = K / np.outer(d, d)
iu = np.triu_indices(N, 1); cos = C[iu]
nb = np.array([C[i, i + 1] for i in range(N - 1)])                       # neighbouring seeds
z_max = (cos.max() - cos.mean()) / cos.std()
pairs = {"cos_mean": float(cos.mean()), "cos_sd": float(cos.std()), "cos_min": float(cos.min()), "cos_max": float(cos.max()),
         "z_of_max_pair": float(z_max), "z_max_expected_if_gaussian": float(np.sqrt(2 * np.log(len(cos)))),
         "neighbour_seed_cos_mean": float(nb.mean()), "size_cv": float(d.std() / d.mean())}

# ---- disjoint groups: cosine between the means of two separate groups of n (formula S / (S + (E-S)/n)) ----
dis = []
for n in sorted({1, 2, 4, 8, 16, 32, 64, N // 2}):
    cs = []
    for _ in range(200):
        p = rng.permutation(N); a, b = p[:n], p[n:2 * n]
        qa = K[np.ix_(a, a)].sum(); qb = K[np.ix_(b, b)].sum(); ab = K[np.ix_(a, b)].sum()
        cs.append(ab / np.sqrt(qa * qb))
    dis.append({"n": n, "cos": float(np.mean(cs)), "p10": float(np.percentile(cs, 10)), "p90": float(np.percentile(cs, 90)),
                "formula": float(1 / (1 + rho / n))})

# ---- rho by module type and by layer ----
by_type = {k[5:]: ESrho(z[k])[2] for k in z.files if k.startswith("type_")}
by_layer = {int(k[6:]): ESrho(z[k])[2] for k in z.files if k.startswith("layer_")}
share = {k[5:]: float(np.trace(z[k]) / np.trace(K)) for k in z.files if k.startswith("type_")}
val = [json.loads(l) for l in open(f"{D}/val.jsonl")] if os.path.exists(f"{D}/val.jsonl") else []
accs = [v["val_acc"] for v in val]

summary = {"N": N, "E": float(E), "S": float(S), "shared_share": float(S / E), "rho": float(rho),
           "size_of_mean_all_N": rows[-1]["size"], "floor_sqrt_S_over_E": float(np.sqrt(S / E)),
           "cos_of_mean_all_N_with_M": float(1 / np.sqrt(1 + rho / N)), "loras_for_cos_0.9": float(rho * 0.81 / 0.19),
           "halves_check": halves, "few_check": few, "pairs_check": pairs, "disjoint_groups_cos": dis,
           "rho_by_type": by_type, "energy_share_by_type": share, "rho_by_layer": by_layer,
           "val_acc_mean": float(np.mean(accs)) if accs else None, "val_acc_sd": float(np.std(accs)) if accs else None,
           "curve": rows}
json.dump(summary, open(f"{D}/shrink_summary.json", "w"), indent=1)

# ---- plot (hf_groups plot.py, figure 1 style) ----
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK2,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.linewidth": 0.6})
fig, (ax, ax2) = plt.subplots(1, 2, figsize=(12, 4.6))
keep = sorted({int(round(v)) for v in np.geomspace(1, N, 30)} | {N})
prow = [r for r in rows if r["n"] in keep]
xs = [r["n"] for r in prow]
xx = np.geomspace(1, N * 1.3, 200)
ax.plot(xx, f(xx), color=INK2, linewidth=1.6, zorder=2, label="formula")
ax.vlines(xs, [r["p10"] for r in prow], [r["p90"] for r in prow], color=BLUE, linewidth=1.4, alpha=0.55, zorder=3)
ax.scatter(xs, [r["size"] for r in prow], s=30, color=BLUE, edgecolor="white", linewidth=1.0, zorder=4,
           label="measured, random subsets")
ax.axhline(np.sqrt(S / E), color=INK2, linewidth=0.8, linestyle=(0, (2, 3)), zorder=1)
ax.text(1.05, np.sqrt(S / E) * 0.97, "shared part", fontsize=7.5, color=INK2, ha="left", va="top")
ax.set_xscale("log", base=2); ax.set_yscale("log")
fmt = matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}")
ax.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([2 ** i for i in range(20) if 2 ** i < N * 0.8] + [N]))
ax.xaxis.set_major_formatter(fmt); ax.yaxis.set_major_formatter(fmt)
ax.yaxis.set_minor_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:g}" if round(v, 6) in (0.2, 0.3, 0.4, 0.5, 0.6, 0.8) else ""))
ax.tick_params(which="both", length=0, labelsize=8)
ax.set_ylim(np.sqrt(S / E) * 0.8, 1.15); ax.set_xlim(0.85, N * 1.25)
ax.grid(True, which="major", color=GRID, linewidth=0.6); ax.set_axisbelow(True)
ax.set_xlabel("LoRAs in the mean (n)"); ax.set_ylabel("size of the mean ÷ size of one LoRA")
ax.set_title(f"Mean of n arithmetic LoRAs shrinks towards the shared part", loc="left", fontsize=11, color=INK,
             fontweight="bold", pad=22)
ax.text(0, 1.035, f"Qwen2.5-0.5B, {N} LoRAs x 6.4k examples (same data, seeds 0-{N-1})   ρ = {rho:.3g}   "
        f"cosine 0.9 needs {rho * 0.81 / 0.19:.0f}", transform=ax.transAxes, fontsize=7.8, color=INK2, va="bottom")
ax.legend(frameon=False, fontsize=8, loc="upper right")
# panel 2: cosines
xx2 = np.geomspace(1, N * 1.3, 200)
ax2.plot(xx2, 1 / np.sqrt(1 + rho / xx2), color=INK2, linewidth=1.6, label="formula: mean of n vs shared update M")
ax2.plot(xx2, 1 / (1 + rho / xx2), color=ORANGE, linewidth=1.2, linestyle=(0, (4, 2)), label="formula: mean of n vs mean of n others")
xd = [r["n"] for r in dis]
ax2.vlines(xd, [r["p10"] for r in dis], [r["p90"] for r in dis], color=ORANGE, linewidth=1.4, alpha=0.55)
ax2.scatter(xd, [r["cos"] for r in dis], s=30, color=ORANGE, edgecolor="white", linewidth=1.0, zorder=4,
            label="measured: two disjoint groups of n")
c90 = rho * 0.81 / 0.19
ax2.axhline(0.9, color=INK2, linewidth=0.8, linestyle=(0, (2, 3))); ax2.axvline(c90, color=INK2, linewidth=0.8, linestyle=(0, (2, 3)))
ax2.text(c90 * 0.95, 0.03, f"cosine 0.9 at n = {c90:.0f}", fontsize=7.5, color=INK2, ha="right")
ax2.set_xscale("log", base=2); ax2.set_ylim(0, 1); ax2.set_xlim(0.85, N * 1.25)
ax2.xaxis.set_major_locator(matplotlib.ticker.FixedLocator([2 ** i for i in range(20) if 2 ** i < N * 0.8] + [N]))
ax2.xaxis.set_major_formatter(fmt); ax2.tick_params(which="both", length=0, labelsize=8)
ax2.grid(True, which="major", color=GRID, linewidth=0.6); ax2.set_axisbelow(True)
ax2.set_xlabel("LoRAs in the mean (n)"); ax2.set_ylabel("cosine")
ax2.set_title("…and points more and more along the shared update", loc="left", fontsize=11, color=INK, fontweight="bold", pad=22)
ax2.text(0, 1.035, f"mean of all {N}: cosine with M = {1 / np.sqrt(1 + rho / N):.3f} (formula)", transform=ax2.transAxes,
         fontsize=7.8, color=INK2, va="bottom")
ax2.legend(frameon=False, fontsize=7.5, loc="upper left")
fig.tight_layout()
fig.savefig(f"{D}/fig_size_curve.png", dpi=160, facecolor="white")

print(json.dumps({k: v for k, v in summary.items() if k != "curve"}, indent=1))
print("n  size   p10    p90    formula")
for r in rows:
    if r["n"] in (1, 2, 4, 8, 16, 24, 32, 64, 95, 128, N):
        print(f"{r['n']:3d} {r['size']:.4f} {r['p10']:.4f} {r['p90']:.4f} {r['formula']:.4f}")
