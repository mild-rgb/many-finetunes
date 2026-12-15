"""Tables and plots for g_curve.py: cosine to the shared update G against the number of LoRAs, 25 vs 50 steps.

Usage: python summarize_g_curve.py G_CURVE_DIR VAL25.jsonl VAL50.jsonl OUT     (numpy, CPU, seconds)
       python summarize_g_curve.py --plot OUT                                 (matplotlib; reads OUT/summary.json)
The first form reads gram_modules.npz, ridge.npz, meta.json and writes OUT/summary.txt and OUT/summary.json (and the
plot if matplotlib is there). The second form only redraws OUT/g_curve.png, so it can run where the arrays are not.

Model: dW_i = g + e_i with independent e_i, so with K = Gram matrix, S = mean off-diagonal (|g|^2), E = mean diagonal:
    rho = (E - S) / S,   cos(mean of n, g) = 1 / sqrt(1 + rho / n),   n(c) = rho c^2 / (1 - c^2).
"Measured" numbers never use that formula: two disjoint groups of n LoRAs are averaged, and the cosine between the two
averages is cos(mean_n, g)^2 if the two errors are independent, so its square root is reported.
"""
import os, sys, json
import numpy as np

TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
need = lambda rho, c=0.9: rho * c * c / (1 - c * c)

def make_plot(summ, OUT):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
    COL = {"25": "#257de0", "50": "#f47230"}
    plt.rcParams.update({"font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                         "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(12.5, 5), gridspec_kw={"width_ratios": [1.25, 1]})
    xs = np.geomspace(1, 1000, 300)
    for s, lw, ms, z in [("50", 5.5, 10, 3), ("25", 1.8, 5, 4)]:          # 50 steps wide underneath, 25 steps thin on top
        rho = summ["groups"]["all modules"][s]["rho"]; c = summ["curve"][s]
        ax.plot(xs, 1 / np.sqrt(1 + rho / xs), color=COL[s], lw=lw, zorder=z, solid_capstyle="round")
        ax.plot(c["n"], c["measured"], "o", ms=ms, color=COL[s], mec="white", mew=1.2, zorder=z + 2)
    r25, r50 = (summ["groups"]["all modules"][s]["rho"] for s in ["25", "50"])
    ax.plot([need(r50)], [0.9], "o", ms=11, mfc="white", mec=INK, mew=1.5, zorder=8)
    ax.annotate(f"cosine 0.9 at {need(r25):.0f} LoRAs (25 steps)\nand {need(r50):.0f} LoRAs (50 steps)", (need(r50), 0.9), xytext=(16, -22),
                textcoords="offset points", ha="left", va="top", color=INK)
    ax.text(1.05, 0.94, "The 25-step and 50-step curves lie on top of each other.", color=MUTED, fontsize=9)
    ax.axhline(0.9, color=MUTED, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.set_xscale("log"); ax.set_xlim(0.9, 1000); ax.set_ylim(0, 1.0); ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
    ax.set_xticks([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000]); ax.set_xticklabels([1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1000]); ax.minorticks_off()
    ax.set_xlabel("LoRAs averaged"); ax.set_ylabel("cosine with the shared update G")
    ax.set_title("Cosine to G against the number of LoRAs averaged (all modules)", loc="left", fontsize=11, color=INK)
    from matplotlib.lines import Line2D
    ax.legend(handles=[Line2D([], [], color=COL["25"], lw=1.8, marker="o", ms=5, mec="white", label="25 steps (32 LoRAs trained)"),
                       Line2D([], [], color=COL["50"], lw=5.5, marker="o", ms=10, mec="white", label="50 steps (190 LoRAs trained)"),
                       Line2D([], [], color=MUTED, marker="o", ls="", ms=7, mec="white", label="dots: measured from two disjoint groups"),
                       Line2D([], [], color=MUTED, lw=2, label="lines: 1 / sqrt(1 + rho / n)")], frameon=False, loc="lower right")
    y = np.arange(len(TYPES) + 1)[::-1].astype(float); names = ["all modules"] + TYPES; h = 0.36
    for i, s in enumerate(["25", "50"]):
        v = [summ["groups"][g][s]["need"]["0.9"] for g in names]
        bx.barh(y + (0.5 - i) * (h + 0.04), v, height=h, color=COL[s], label=f"{s} steps", zorder=3)
        for yy, x in zip(y + (0.5 - i) * (h + 0.04), v): bx.text(x + 4, yy, f"{x:.0f}", va="center", ha="left", fontsize=9, color=INK)
    bx.set_yticks(y); bx.set_yticklabels(names); bx.tick_params(axis="y", length=0, labelcolor=INK)
    bx.grid(axis="x", color=GRID, lw=1); bx.set_axisbelow(True); bx.set_xlabel("LoRAs to average for cosine 0.9")
    bx.set_title("By module type", loc="left", fontsize=11, color=INK); bx.legend(frameon=False, loc="lower right")
    bx.set_xlim(0, max(max(summ["groups"][g][s]["need"]["0.9"] for g in names) for s in ["25", "50"]) * 1.15)
    fig.tight_layout(); fig.savefig(f"{OUT}/g_curve.png", dpi=200, facecolor="white")

if sys.argv[1] == "--plot":
    make_plot(json.load(open(f"{sys.argv[2]}/summary.json")), sys.argv[2]); sys.exit()

D, VAL25, VAL50, OUT = sys.argv[1:5]; os.makedirs(OUT, exist_ok=True)
meta = json.load(open(f"{D}/meta.json")); G = np.load(f"{D}/gram_modules.npz"); R = np.load(f"{D}/ridge.npz")
mods = meta["mods"]; LAMS = meta["lams"]
typ = np.array([m.split(".")[-1] for m in mods])
K = {"25": G["K_s25"].astype(np.float64), "50": G["K_s50"].astype(np.float64)}; Kx = G["K_x"].astype(np.float64)
N = {s: K[s].shape[1] for s in K}
TARGETS = [0.8, 0.9, 0.95, 0.99]
lines = []
def P(s=""):
    print(s); lines.append(s)

def ES(k):
    n = len(k); E = np.trace(k) / n; S = (k.sum() - np.trace(k)) / (n * (n - 1)); return E, S, (E - S) / S
def boot(k, B=400, seed=0):
    """Spread of rho when the LoRAs are resampled (pairs of the same LoRA are dropped from the off-diagonal mean)."""
    rng = np.random.default_rng(seed); n = len(k); out = []
    for _ in range(B):
        s = rng.integers(0, n, n); kk = k[np.ix_(s, s)]; off = s[:, None] != s[None, :]
        E = np.diag(k)[s].mean(); S = kk[off].mean(); out.append((E - S) / S)
    return np.percentile(out, [2.5, 97.5])
def split_half(k, n, draws=300, seed=0):
    rng = np.random.default_rng(seed); out = []
    for _ in range(draws):
        p = rng.permutation(len(k)); a, b = p[:n], p[n:2 * n]
        out.append(k[np.ix_(a, b)].sum() / np.sqrt(k[np.ix_(a, a)].sum() * k[np.ix_(b, b)].sum()))
    return float(np.sqrt(np.mean(out)))
def vs_rest(k, n, draws=300, seed=0):
    """Uncorrected: cosine between the mean of n LoRAs and the mean of all the others."""
    rng = np.random.default_rng(seed); out = []
    for _ in range(draws):
        p = rng.permutation(len(k)); a, b = p[:n], p[n:]
        out.append(k[np.ix_(a, b)].sum() / np.sqrt(k[np.ix_(a, a)].sum() * k[np.ix_(b, b)].sum()))
    return float(np.mean(out))

groups = {"all modules": np.ones(len(mods), bool), **{t: typ == t for t in TYPES}}
summ = {"N": N, "groups": {}, "targets": TARGETS}

P("=" * 110)
P("1. Averaging n LoRA updates: cosine to the shared update g (g is G up to a per-module factor)")
P("=" * 110)
P(f"25-step set: {N['25']} LoRAs (seeds 0-{N['25'] - 1}).  50-step set: {N['50']} LoRAs (seeds 0-{N['50'] - 1}).")
P("Updates of all modules in a group are concatenated into one vector (dW = (alpha/r) B A, as in gram.npz).")
P("rho = (own part) / (shared part) of one LoRA's squared norm.  n(c) = LoRAs to average for cosine c with g.\n")
P(f"{'group':<12} {'steps':>5} {'|dW|^2':>9} {'shared':>9} {'rho':>7} {'95% range':>13} | " + " ".join(f"n({c})".rjust(7) for c in TARGETS))
for g, mask in groups.items():
    summ["groups"][g] = {}
    for s in ["25", "50", "50 (same seeds)"]:
        k = K[s[:2]][mask].sum(0)
        if s.endswith(")"): k = k[:N["25"], :N["25"]]
        E, S, rho = ES(k); lo, hi = boot(k)
        summ["groups"][g][s] = {"E": E, "S": S, "rho": rho, "rho_lo": lo, "rho_hi": hi, "need": {str(c): need(rho, c) for c in TARGETS}}
        P(f"{g:<12} {s[:2]:>5} {E:9.4g} {S:9.4g} {rho:7.1f} {f'{lo:.1f}-{hi:.1f}':>13} | " + " ".join(f"{need(rho, c):7.0f}" for c in TARGETS)
          + ("   <- 50 steps, only the seeds the 25-step set has" if s.endswith(")") else ""))
    P()

P("Median over the modules of a type when each module is scored by itself (no concatenation):")
P(f"{'type':<12} {'in dim':>6} | {'rho 25':>7} {'n(0.9) 25':>9} | {'rho 50':>7} {'n(0.9) 50':>9} | window model (in+1)/r")
rho_mod = {s: np.array([ES(K[s][j])[2] for j in range(len(mods))]) for s in K}
for t in TYPES:
    m = typ == t; ind = meta["shapes"][mods[int(np.argmax(m))]][1]
    P(f"{t:<12} {ind:>6} | {np.median(rho_mod['25'][m]):7.1f} {need(np.median(rho_mod['25'][m])):9.0f} | {np.median(rho_mod['50'][m]):7.1f} {need(np.median(rho_mod['50'][m])):9.0f} | {(ind + 1) / meta['rank']:.0f}")
m = np.ones(len(mods), bool)
P(f"{'all':<12} {'':>6} | {np.median(rho_mod['25']):7.1f} {need(np.median(rho_mod['25'])):9.0f} | {np.median(rho_mod['50']):7.1f} {need(np.median(rho_mod['50'])):9.0f} |")
summ["rho_module"] = {s: rho_mod[s].tolist() for s in rho_mod}

P("\nCheck of the curve, all modules concatenated. 'measured' = sqrt of the cosine between the means of two disjoint")
P("groups of n LoRAs (300 random draws). 'formula' = 1/sqrt(1 + rho/n). 'vs rest' = raw cosine between the mean of n")
P("and the mean of all the other LoRAs (uncorrected, so it is capped by how noisy that reference still is).")
summ["curve"] = {}
for s in ["25", "50"]:
    k = K[s].sum(0); rho = ES(k)[2]; ns = [n for n in [1, 2, 4, 8, 16, 32, 64, 95] if 2 * n <= N[s]]
    meas = [split_half(k, n) for n in ns]; rest = [vs_rest(k, n) for n in ns]
    summ["curve"][s] = {"n": ns, "measured": meas, "formula": [1 / np.sqrt(1 + rho / n) for n in ns], "vs_rest": rest}
    P(f"\n{s} steps    n        " + " ".join(f"{n:>6}" for n in ns))
    P("            measured " + " ".join(f"{x:6.3f}" for x in meas))
    P("            formula  " + " ".join(f"{1 / np.sqrt(1 + rho / n):6.3f}" for n in ns))
    P("            vs rest  " + " ".join(f"{x:6.3f}" for x in rest))

P("\nHow small can the trial be? n(0.9) for all modules, estimated from only the first m LoRAs of each set:")
for s in ["25", "50"]:
    k = K[s].sum(0); ms = [m for m in [4, 8, 16, 32, 64, 128, 190] if m <= N[s]]
    P(f"  {s} steps: " + "  ".join(f"m={m}: {need(ES(k[:m, :m])[2]):.0f}" for m in ms))

P("\n" + "=" * 110)
P("2. Is the shared update the same at 25 and 50 steps?")
P("=" * 110)
P("cos(g25, g50): mean inner product between a 25-step and a 50-step LoRA of DIFFERENT seeds, over sqrt(S25 S50).")
P("same seed / other seed: plain cosine between one 25-step and one 50-step LoRA update (same seed = same A init, and")
P("the 25-step run saw the first 25 batches of the 50-step run).   size ratio = |g25| / |g50|.\n")
P(f"{'group':<12} {'cos(g25,g50)':>12} {'size ratio':>10} {'same seed':>10} {'other seed':>10}")
n25 = N["25"]; off = ~np.eye(n25, N["50"], dtype=bool); summ["cross"] = {}
for g, mask in groups.items():
    kx = Kx[mask].sum(0); k25 = K["25"][mask].sum(0); k50 = K["50"][mask].sum(0)
    S25, S50 = ES(k25)[1], ES(k50)[1]; cg = kx[off].mean() / np.sqrt(S25 * S50)
    d = np.sqrt(np.outer(np.diag(k25), np.diag(k50))); c = kx / d
    same = np.mean([c[i, i] for i in range(n25)]); other = c[off].mean()
    summ["cross"][g] = {"cos_g": cg, "size_ratio": np.sqrt(S25 / S50), "same_seed": same, "other_seed": other}
    P(f"{g:<12} {cg:12.3f} {np.sqrt(S25 / S50):10.3f} {same:10.3f} {other:10.4f}")

P("\n" + "=" * 110)
P("3. Window fit (ridge regression of B_i = G A_i^T) instead of the plain mean")
P("=" * 110)
P("Median over modules of the cosine between the estimate from n LoRAs and the shared update g of the LoRAs it did not")
P("see (noise-corrected: <G_hat, mean of the rest> / (|G_hat| |g|), |g|^2 from the off-diagonal Gram entries of the rest).")
P("'mean' is the same score for the plain mean (the ridge with a huge penalty); 'window' takes, per n, the ridge strength")
P("with the best median. 'window, own limit' = sqrt of the cosine between two window fits from disjoint LoRAs.\n")
summ["ridge"] = {}
for s, key in [("25", "s25"), ("50", "s50")]:
    NS = meta["sets"][key]["NS"]; num, gg, s2, cross = R[f"num_{key}"], R[f"gg_{key}"], R[f"s2_{key}"], R[f"cross_{key}"]
    cosg = num / np.sqrt(gg * s2[..., None])                                  # [module, n, draw, lam]
    cosg = np.nanmean(cosg, axis=2)                                           # over draws
    nd = gg.shape[2]
    own = cross / np.sqrt(gg[:, :, 0:nd:2] * gg[:, :, 1:nd:2])                 # [module, n, pair, lam]
    own = np.sqrt(np.clip(np.nanmean(own, axis=2), 0, None))
    summ["ridge"][s] = {"n": NS}
    for g, mask in groups.items():
        med = np.nanmedian(cosg[mask], axis=0); medo = np.nanmedian(own[mask], axis=0)        # [n, lam]
        best = np.nanargmax(med[:, :-1], axis=1); form = [np.median(1 / np.sqrt(1 + rho_mod[s][mask] / n)) for n in NS]
        row = {"mean": med[:, -1].tolist(), "window": [float(med[a, b]) for a, b in enumerate(best)], "lam": [LAMS[b] for b in best],
               "formula": form, "own": [float(np.nanmax(medo[a, :-1])) if np.isfinite(medo[a, :-1]).any() else None for a in range(len(NS))]}
        summ["ridge"][s][g] = row
        P(f"{s} steps, {g:<12} n   " + " ".join(f"{n:>6}" for n in NS))
        P(f"{'':<22} mean " + " ".join(f"{x:6.3f}" for x in row["mean"]))
        P(f"{'':<16} mean formula " + " ".join(f"{x:6.3f}" for x in row["formula"]))
        P(f"{'':<20} window " + " ".join(f"{x:6.3f}" for x in row["window"]))
        P(f"{'':<11} ridge strength  " + " ".join(f"{x:>6g}" for x in row["lam"]))
        P(f"{'':<9} window, own limit " + " ".join("     -" if x is None else f"{x:6.3f}" for x in row["own"]))
        P()

P("=" * 110)
P("4. Accuracy of the single LoRAs (first 500 val questions, the training-time eval)")
P("=" * 110)
v25 = [json.loads(l) for l in open(VAL25)]; v50 = [json.loads(l) for l in open(VAL50)]
a25 = np.array([r["val_acc"] for r in v25]); a50 = np.array([r["val_acc"] for r in v50]); a50s = a50[:len(a25)]
l25 = np.array([r["loss_last10"] for r in v25]); l50 = np.array([r["loss_last10"] for r in v50])
P(f"25 steps: {100 * a25.mean():.1f}% (range {100 * a25.min():.1f}-{100 * a25.max():.1f}, {len(a25)} LoRAs), loss over the last 10 steps {l25.mean():.3f}")
P(f"50 steps: {100 * a50.mean():.1f}% (range {100 * a50.min():.1f}-{100 * a50.max():.1f}, {len(a50)} LoRAs), loss over the last 10 steps {l50.mean():.3f};"
  f" same seeds as the 25-step set: {100 * a50s.mean():.1f}%")
P("Base model in this eval: 48.2% (runs/many190/mean_log.txt).")
summ["val"] = {"acc25": a25.mean(), "acc50": a50.mean(), "acc50_same_seeds": a50s.mean(), "loss25": l25.mean(), "loss50": l50.mean()}
if "repro50" in meta:
    r = meta["repro50"]
    P(f"\nReproduction check: seeds {r['seeds']} retrained at 50 steps on the pod against the originals: cosine of the update "
      + ", ".join(f"{x:.3f}" for x in r["cos_dW"]) + "; cosine of A " + ", ".join(f"{x:.4f}" for x in r["cos_A"])
      + " (A of another seed: " + ", ".join(f"{x:.4f}" for x in r["cos_A_other_seed"]) + ").")
    summ["repro50"] = r

open(f"{OUT}/summary.txt", "w").write("\n".join(lines) + "\n")
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1, default=float)
try:
    make_plot(json.load(open(f"{OUT}/summary.json")), OUT)
except ImportError:
    print("matplotlib missing: run with --plot OUT where it is installed")
