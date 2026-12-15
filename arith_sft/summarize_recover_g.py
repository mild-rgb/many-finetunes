"""Tables and plots for recover_g.py.  Usage: python summarize_recover_g.py OUT_DIR  (reads results.json, clf.json, evals.json;
writes summary.txt, recover_g.png, recover_g_accuracy.png). Numpy and matplotlib only."""
import sys, json, os
import numpy as np

OUT = sys.argv[1]
R = json.load(open(f"{OUT}/results.json")); NS = R["NS"]; DR = {int(k): v for k, v in R["draws"].items()}
mods = list(R["mod"]); type_of = lambda m: m.split(".")[-1]
EV = json.load(open(f"{OUT}/evals.json")) if os.path.exists(f"{OUT}/evals.json") else None
lines = []
def P(s=""):
    print(s); lines.append(s)

def agg(fn, n, sel=lambda m: True):
    """Median over modules of the mean over draws."""
    return float(np.median([np.mean([fn(R["mod"][m]["sub"][f"{n}_{d}"]) for d in range(DR[n])]) for m in mods if sel(m)]))
def spread(fn, n):
    """Standard deviation over draws of the module-median (how much the result depends on which LoRAs were drawn)."""
    v = [np.median([fn(R["mod"][m]["sub"][f"{n}_{d}"]) for m in mods]) for d in range(DR[n])]
    return float(np.std(v)) if len(v) > 1 else float("nan")
row = lambda name, fn, fmt="{:7.3f}": P(f"   {name:22s}" + "".join(fmt.format(agg(fn, n)) for n in NS))
head = lambda: P(f"   {'':22s}" + "".join(f"{'n=' + str(n):>7s}" for n in NS))

P(f"{R['N']} LoRAs: {len(R['pool'])} to estimate from, {len(R['val'])} to tune one ridge and one rescale per module, {len(R['test'])} to test on. "
  f"{len(mods)} modules.")
P("All numbers: median over modules of the mean over draws (4 disjoint draws for n <= 32, 2 for n = 64, 1 for n = 128).")
P()
P("1. G itself: predict B of an unseen LoRA from its A alone (B_hat = G_hat A^T). R^2 on the 46 test LoRAs")
head()
row("coverage (ceiling)", lambda r: r["coverage"])
row("mean, best rescale", lambda r: r["fit"]["mean_fit"]["cos"] ** 2 * np.sign(r["fit"]["mean_fit"]["cos"]))
row("mean, val rescale", lambda r: r["fit"]["mean_fit"]["r2"])
row("mean, norm-matched", lambda r: r["fit"]["mean_nm"]["r2"])
row("mean, unbiased 3in/r", lambda r: r["fit"]["mean_th"]["r2"], "{:7.1f}")
row("window (ridge)", lambda r: r["fit"]["window"]["r2"])
row("window, best rescale", lambda r: r["fit"]["window"]["cos"] ** 2)
row("window null (wrong A)", lambda r: r["fit"]["window"]["cos_null"])
P("   mean projected on the top-k output directions of ..., val rescale:")
for lab, nm in (("own", "the mean itself"), ("second", "second moment"), ("clf1", "classifier, n noise"), ("clfN", "classifier, 512 noise")):
    for k in (4, 16): row(f"  {nm[:17]} k={k}", lambda r: r["fit"][f"mean_{lab}{k}"]["r2"])
P("   ridge strength picked on val (median): " + " ".join(f"n={n}: {np.median([R['mod'][m]['sub'][f'{n}_0']['ridge'] for m in mods]):g}" for n in NS))
P("   spread over draws (sd of the module-median): mean " + " ".join(f"{spread(lambda r: r['fit']['mean_fit']['r2'], n):.3f}" for n in NS[:-1]) +
  " | window " + " ".join(f"{spread(lambda r: r['fit']['window']['r2'], n):.3f}" for n in NS[:-1]))
P()
P("   by module type, window R^2 / mean (val rescale) R^2")
for t in sorted({type_of(m) for m in mods}):
    s = lambda m: type_of(m) == t
    P(f"   {t:22s}" + "".join(f"  {agg(lambda r: r['fit']['window']['r2'], n, s):.2f}/{agg(lambda r: r['fit']['mean_fit']['r2'], n, s):.2f}" for n in NS))
P()
ESTS = (("mean", "mean update"), ("window", "window fit"), ("second", "second moment"), ("clf1", "classifier, n noise"), ("clfN", "classifier, 512 noise"))
for key, title in (("en", "share of an unseen LoRA's energy |dW|^2 inside the top-k directions"),
                   ("ov_mean", "overlap with the top-k directions of the held-out LoRAs' mean update"),
                   ("ov_sec", "overlap with the top-k directions of the held-out LoRAs' second moment")):
    P(f"2. Output directions: {title}")
    for k in (1, 4, 16):
        P(f"   k = {k}"); head()
        for e, nm in ESTS: row(nm, lambda r: r["dirs"][e][f"{key}{k}"])
        if key == "en":
            ref = {rn: np.median([R["mod"][m]["ref"][rn][f"en{k}"] for m in mods]) for rn in ("mean", "sec")}
            P(f"   {'reference (62 held-out)':22s} mean {ref['mean']:.3f}  second moment {ref['sec']:.3f}   chance {np.median([k / R['mod'][m]['out'] for m in mods]):.4f}")
    P()
if R.get("iter_check"):
    P("   check of the block power iteration used for the 4864-wide modules against a dense eigendecomposition (overlap, 1 = same):")
    for k, v in R["iter_check"].items(): P(f"      {k}: " + " ".join(f"k={kk} {vv:.4f}" for kk, vv in v.items()))
    P()
if os.path.exists(f"{OUT}/clf.json"):
    C = json.load(open(f"{OUT}/clf.json"))
    P("3. The classifier as a classifier (pool LoRAs it was not trained on)")
    head()
    g = lambda var, key: "".join(f"{np.mean([C[f'{n}_{d}_{var}'].get(key, np.nan) for d in range(DR[n])]):7.3f}" for n in NS)
    P(f"   {'n noise: LoRA recall':22s}" + g("clf1", "heldout_lora_recall"))
    P(f"   {'n noise: noise reject':22s}" + g("clf1", "heldout_noise_reject"))
    P(f"   {'512 noise: LoRA recall':22s}" + g("clfN", "heldout_lora_recall"))
    P()
if EV:
    E = EV["evals"]; nq = EV["NQ"]; se = 100 * (0.25 / nq) ** 0.5
    names = [k.split("|")[0] for k in E if "|" in k]; names = list(dict.fromkeys(names))
    tr = [100 * v["acc"] for k, v in E.items() if k.startswith("trained_lora")]
    P(f"4. Task accuracy (%), {nq} val questions, G_hat seen through a fresh random A (mean over up to 2 draws; +-{2 * se:.1f} per number)")
    P(f"   base model {100 * E['base']['acc']:.1f} | trained LoRAs {' '.join(f'{x:.1f}' for x in tr)} (mean {np.mean(tr):.1f})")
    head()
    for nm in names:
        P(f"   {nm:22s}" + "".join(f"{100 * np.mean([E[f'{nm}|{n}|{d}']['acc'] for d in range(2) if f'{nm}|{n}|{d}' in E]):7.1f}" for n in NS))
    P()
if os.path.exists(f"{OUT}/controls.json"):
    C = json.load(open(f"{OUT}/controls.json"))
    P(f"5. Control (recover_g_controls.py): mean with the unbiased scale, accuracy (%) on {C['NQ']} val questions, base {100 * C['base']:.1f}")
    P("   coupled = (G_hat A1^T) A1 as in table 4; coupled2 = a second fresh A; decoupled = (G_hat A2^T) A1: B built from one random A, read through another")
    ns = sorted({int(k.split("|")[1]) for k in C if "|" in k})
    P(f"   {'':22s}" + "".join(f"{'n=' + str(n):>7s}" for n in ns))
    for nm in ("coupled", "coupled2", "decoupled"): P(f"   {nm:22s}" + "".join(f"{100 * C[f'{nm}|{n}']:7.1f}" for n in ns))
    P()
open(f"{OUT}/summary.txt", "w").write("\n".join(lines) + "\n")

# ---------------------------------------------------------------- plots
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.25})
COL = {"mean": "#1f77b4", "window": "#d62728", "second": "#7f7f7f", "clf1": "#2ca02c", "clfN": "#9467bd"}
LAB = {"mean": "mean of the updates", "window": "window fit (ridge)", "second": "output second moment (no training)",
       "clf1": "quadratic classifier, n noise samples", "clfN": "quadratic classifier, 512 noise samples"}
fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
a = ax[0]
a.plot(NS, [agg(lambda r: r["coverage"], n) for n in NS], ":", color="k", lw=1, label="ceiling: share of a new A inside the seen A's")
a.plot(NS, [agg(lambda r: r["fit"]["mean_fit"]["r2"], n) for n in NS], "o-", color=COL["mean"], label="mean of the updates (rescaled)")
a.plot(NS, [agg(lambda r: r["fit"]["window"]["r2"], n) for n in NS], "o-", color=COL["window"], label=LAB["window"])
a.plot(NS, [agg(lambda r: r["fit"]["mean_clfN4"]["r2"], n) for n in NS], "s--", color=COL["clfN"], ms=4, label="mean kept only in the classifier's top 4 directions")
a.plot(NS, [agg(lambda r: r["fit"]["mean_clfN16"]["r2"], n) for n in NS], "^--", color=COL["clfN"], ms=4, alpha=0.6, label="... top 16 directions")
a.set_xscale("log", base=2); a.set_xticks(NS); a.set_xticklabels(NS); a.set_ylim(-0.02, 1.02)
a.set_xlabel("LoRAs used (n)"); a.set_ylabel("R² of predicted B on unseen LoRAs"); a.set_title("Recovering G itself (input side included)", loc="left")
a.legend(frameon=False, fontsize=8, loc="upper left")
for a, k in ((ax[1], 1), (ax[2], 4)):
    for e in ("mean", "window", "second", "clf1", "clfN"):
        a.plot(NS, [agg(lambda r: r["dirs"][e][f"en{k}"], n) for n in NS], "o-" if e in ("mean", "window") else "s--", color=COL[e], ms=4, label=LAB[e])
    a.axhline(np.median([R["mod"][m]["ref"]["mean"][f"en{k}"] for m in mods]), color="k", ls=":", lw=1, label="reference from the 62 held-out LoRAs")
    a.set_xscale("log", base=2); a.set_xticks(NS); a.set_xticklabels(NS); a.set_xlabel("LoRAs used (n)")
    a.set_ylabel("share of an unseen LoRA's energy captured"); a.set_title(f"Output directions only: top {k}", loc="left"); a.set_ylim(0, None)
ax[2].legend(frameon=False, fontsize=8, loc="lower right")
fig.tight_layout(); fig.savefig(f"{OUT}/recover_g.png", dpi=160); plt.close(fig)
if EV:
    E = EV["evals"]; nq = EV["NQ"]
    fig, a = plt.subplots(figsize=(8.5, 4.8))
    ST = {"mean_th": ("mean, unbiased scale (3·in/r)", "#1f77b4", "x:"), "mean_nm": ("mean, norm-matched", "#1f77b4", "^--"),
          "mean_fit": ("mean, rescaled to predict B best", "#1f77b4", "o-"), "window": ("window fit (ridge)", "#d62728", "o-"),
          "mean_own4": ("mean, its own top 4 output directions", "#7f7f7f", "s--"),
          "mean_clfN4": ("mean in the classifier's top 4 directions", "#9467bd", "s--"),
          "mean_clfN16": ("mean in the classifier's top 16 directions", "#9467bd", "^--")}
    for nm, (lab, col, st) in ST.items():
        ys = [[100 * E[f"{nm}|{n}|{d}"]["acc"] for d in range(2) if f"{nm}|{n}|{d}" in E] for n in NS]
        if not any(ys): continue
        a.plot(NS, [np.mean(y) for y in ys], st, color=col, ms=5, label=lab)
        for n, y in zip(NS, ys):
            if len(y) > 1: a.plot([n, n], [min(y), max(y)], color=col, lw=1, alpha=0.5)
    tr = [100 * v["acc"] for k, v in E.items() if k.startswith("trained_lora")]
    a.axhline(np.mean(tr), color="k", ls="--", lw=1); a.text(NS[0], np.mean(tr) + 0.6, f"trained LoRAs {np.mean(tr):.1f}%", fontsize=8)
    a.axhline(100 * E["base"]["acc"], color="k", ls=":", lw=1); a.text(NS[0], 100 * E["base"]["acc"] + 0.6, f"base model {100 * E['base']['acc']:.1f}%", fontsize=8)
    a.set_xscale("log", base=2); a.set_xticks(NS); a.set_xticklabels(NS); a.set_xlabel("LoRAs used to estimate G (n)")
    a.set_ylabel(f"accuracy on {nq} val questions (%)"); a.set_title("An untrained LoRA built from the estimate: dW = (Ĝ Aᵀ) A, fresh random A", loc="left")
    a.legend(frameon=False, fontsize=8, loc="lower right"); fig.tight_layout(); fig.savefig(f"{OUT}/recover_g_accuracy.png", dpi=160); plt.close(fig)
