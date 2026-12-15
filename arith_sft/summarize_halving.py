"""Tables and plots for the step-halving programme (run_halving.py, eval_g.py).

Usage: python summarize_halving.py IN OUT      (numpy + matplotlib, CPU, seconds)
IN holds what upload_halving.py sent to the HF repo under halving/: steps{50,25,12,06,03}/rho.json and val*.jsonl,
eval/results.jsonl, eval/stats.json, eval/meta.json. Writes OUT/summary.txt, OUT/summary.json, OUT/halving.png.
"""
import os, sys, json, glob
import numpy as np

IN, OUT = sys.argv[1], sys.argv[2]
HERE = os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
STEPS = [3, 6, 12, 25, 50]
TYPES = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
val = [json.loads(l) for l in open(f"{HERE}/val.jsonl")]
ops = np.array([r["op"] for r in val])
res = {}
for l in open(f"{IN}/eval/results.jsonl"):
    r = json.loads(l); r["ok"] = np.unpackbits(np.frombuffer(bytes.fromhex(r["bits"]), dtype=np.uint8))[:len(val)].astype(bool); res[r["key"]] = r
stats = json.load(open(f"{IN}/eval/stats.json")); meta = json.load(open(f"{IN}/eval/meta.json"))
names = stats["names"]; CS = meta["cs"]
typ = np.array([n.split(".")[-1] for n in names])
gg = {k: np.array(v) for k, v in stats["gg"].items()}
def G(s, t): return gg[f"{s},{t}"] if f"{s},{t}" in gg else gg[f"{t},{s}"]
def cosG(s, t, m=slice(None)): return G(s, t)[m].sum() / np.sqrt(G(s, s)[m].sum() * G(t, t)[m].sum())
lines = []; summ = {"steps": STEPS, "rows": {}, "sweep": {}, "cos": {}, "size": {}}
def P(s=""): lines.append(s); print(s)

# ---- 1. how many LoRAs, and how close their mean is to G ----
P("1. LoRAs trained per step count and how well their mean pins down the shared update G")
P("   rho = (a LoRA's own part) / (shared part), from the Gram matrix of all LoRAs at that step count.")
P("   cosine(mean, G): formula 1/sqrt(1 + rho/n); 'measured' = split by even/odd seed, no formula.")
P()
P("   steps  LoRAs    rho    needed for 0.9   cosine (formula)  cosine (measured)   one LoRA alone, 500 val")
for s in STEPS:
    rho = json.load(open(f"{IN}/steps{s:02d}/rho.json"))
    vals = {}
    old = {25: f"{HERE}/runs/steps25/val.jsonl", 50: f"{HERE}/runs/many190/val.jsonl"}.get(s)      # seeds trained in earlier runs
    for f in ([old] if old else []) + sorted(glob.glob(f"{IN}/steps{s:02d}/val*.jsonl")):
        for l in open(f): r = json.loads(l); vals[r["lora"]] = r["val_acc"]
    meas = float(np.sqrt(G(s, s).sum() / np.array(stats["mean_sq"][str(s)]).sum()))
    row = {"N": rho["N"], "rho": rho["rho"], "need": rho["rho"] * 0.81 / 0.19, "cos_formula": rho["cos_mean"], "cos_measured": meas,
           "single_val500": float(np.mean(list(vals.values()))) if vals else None, "n_val": len(vals)}
    summ["rows"][s] = row
    P(f"   {s:5d}  {row['N']:5d}  {row['rho']:6.2f}  {row['need']:10.0f}       {row['cos_formula']:10.4f}  {row['cos_measured']:14.4f}"
      + (f"   {100 * row['single_val500']:14.1f}%  ({row['n_val']} LoRAs)" if vals else ""))
P()

# ---- 2. accuracy of G, added to the weights as a full-rank update ----
base = res["base"]["acc"]
P("2. Arithmetic accuracy, 2,000 validation questions, fp32, greedy  (base model %.1f%%)" % (100 * base))
P("   'one LoRA' = mean over seeds 0-7, each merged into the weights. 'G' = base weights + c x (mean update of all LoRAs).")
P("   c = 1 is the shared part as each LoRA carries it. 'G scale' multiplies by 3 x in / r (168 or 912), the size G would")
P("   have in the window picture before a rank-16 random A shrinks it.")
P()
P("   steps   one LoRA (min-max)      G, c=1    even half  odd half    best c    at best c   G scale")
for s in STEPS:
    one = [res[f"s{s}|lora{k}"]["acc"] for k in range(8)]
    sw = {c: res[f"s{s}|mean|c={c:g}"]["acc"] for c in CS}
    cb = max(sw, key=sw.get)
    row = summ["rows"][s]; row.update(one=float(np.mean(one)), one_min=min(one), one_max=max(one), g1=sw[1.0], half0=res[f"s{s}|half0|c=1"]["acc"],
                                       half1=res[f"s{s}|half1|c=1"]["acc"], best_c=cb, best=sw[cb], gscale=res[f"s{s}|mean|Gscale"]["acc"])
    summ["sweep"][s] = [sw[c] for c in CS]
    P(f"   {s:5d}   {100 * row['one']:5.1f}% ({100 * min(one):.1f}-{100 * max(one):.1f})   {100 * row['g1']:6.1f}%   {100 * row['half0']:6.1f}%   {100 * row['half1']:6.1f}%"
      f"   {cb:7g}   {100 * sw[cb]:7.1f}%   {100 * row['gscale']:6.1f}%")
P()
P("   Accuracy (%) of base + c x G-mean, by multiplier c")
P("   steps " + "".join(f"{c:7g}" for c in CS))
for s in STEPS: P(f"   {s:5d} " + "".join(f"{100 * a:7.1f}" for a in summ["sweep"][s]))
P()
P("   By operation, c = 1 (%):          +       -       *       /      all")
def byop(ok): return "".join(f"{100 * ok[ops == o].mean():8.1f}" for o in "+-*/") + f"{100 * ok.mean():8.1f}"
P("   base                       " + byop(res["base"]["ok"]))
summ["byop"] = {"base": {o: float(res["base"]["ok"][ops == o].mean()) for o in "+-*/"}}
for s in STEPS:
    ok = res[f"s{s}|mean|c=1"]["ok"]; P(f"   G at {s:2d} steps              " + byop(ok))
    summ["byop"][s] = {o: float(ok[ops == o].mean()) for o in "+-*/"}
P()

# ---- 3. how the G's relate to each other ----
P("3. The shared updates compared (all 168 modules; inner products taken between even-seed and odd-seed means,")
P("   so leftover noise does not inflate them)")
P()
P("   direction: cosine(G at row, G at column)")
P("   steps " + "".join(f"{t:8d}" for t in STEPS))
for s in STEPS:
    P(f"   {s:5d} " + "".join(f"{cosG(s, t):8.3f}" if t != s else "       1" for t in STEPS))
    summ["cos"][s] = {t: float(cosG(s, t)) for t in STEPS}
P()
P("   size: |G| relative to |G at 50 steps|, all modules and by module type")
P("   steps      all " + "".join(f"{t.replace('_proj', ''):>8s}" for t in TYPES))
for s in STEPS:
    r = {"all": float(np.sqrt(G(s, s).sum() / G(50, 50).sum()))}
    for t in TYPES: r[t] = float(np.sqrt(G(s, s)[typ == t].sum() / G(50, 50)[typ == t].sum()))
    summ["size"][s] = r
    P(f"   {s:5d} {r['all']:8.3f} " + "".join(f"{r[t]:8.3f}" for t in TYPES))
P()
P("   direction by module type: cosine(G at s steps, G at 50 steps)")
P("   steps      all " + "".join(f"{t.replace('_proj', ''):>8s}" for t in TYPES))
summ["cos_type_vs50"] = {}
for s in STEPS[:-1]:
    r = {t: float(cosG(s, 50, typ == t)) for t in TYPES}; summ["cos_type_vs50"][s] = r
    P(f"   {s:5d} {cosG(s, 50):8.3f} " + "".join(f"{r[t]:8.3f}" for t in TYPES))
summ["base"] = base; summ["cs"] = CS
open(f"{OUT}/summary.txt", "w").write("\n".join(lines) + "\n")
json.dump(summ, open(f"{OUT}/summary.json", "w"), indent=1)

# ---- plot ----
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
SEQ = {3: "#84b9f3", 6: "#519ced", 12: "#257de0", 25: "#1757ac", 50: "#0e3d7e"}       # one hue, light to dark = more steps
BLUE, ORANGE = "#257de0", "#f47230"
plt.rcParams.update({"font.size": 10, "axes.edgecolor": AXIS, "axes.labelcolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED,
                     "text.color": INK, "axes.spines.top": False, "axes.spines.right": False, "font.family": "DejaVu Sans"})
fig, (ax, bx) = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw={"width_ratios": [1, 1.25]})
x = np.arange(len(STEPS))
one = [100 * summ["rows"][s]["one"] for s in STEPS]; g1 = [100 * summ["rows"][s]["g1"] for s in STEPS]
ax.axhline(100 * base, color=MUTED, lw=1, ls=(0, (4, 3))); ax.text(len(STEPS) - 1, 100 * base - 1.2, f"base model {100 * base:.1f}%", color=MUTED, ha="right", va="top", fontsize=9)
ax.plot(x, one, "-o", color=ORANGE, lw=2, ms=8, mec="white", mew=1.5, label="one LoRA (mean of 8 seeds)")
ax.plot(x, g1, "-o", color=BLUE, lw=2, ms=8, mec="white", mew=1.5, label="shared update G (mean of all LoRAs)")
for i in x:
    up = g1[i] >= one[i]
    ax.annotate(f"{g1[i]:.1f}", (i, g1[i]), xytext=(0, 9 if up else -14), textcoords="offset points", ha="center", color=INK, fontsize=9)
    ax.annotate(f"{one[i]:.1f}", (i, one[i]), xytext=(0, -14 if up else 9), textcoords="offset points", ha="center", color=INK, fontsize=9)
ax.set_xticks(x); ax.set_xticklabels(STEPS); ax.set_xlabel("training steps"); ax.set_ylabel("accuracy, 2,000 validation questions (%)")
ax.set_ylim(min(100 * base, min(one + g1)) - 6, 90); ax.grid(axis="y", color=GRID, lw=1); ax.set_axisbelow(True)
ax.legend(frameon=False, loc="lower right", bbox_to_anchor=(1, 0.12)); ax.set_title("Accuracy of the shared update at each step count", loc="left", fontsize=11)
for s in STEPS:
    y = [100 * a for a in summ["sweep"][s]]
    bx.plot(CS, y, "-", color=SEQ[s], lw=2); bx.plot(CS, y, "o", color=SEQ[s], ms=5, mec="white", mew=1)
    bx.annotate(f"{s} steps", (CS[0], y[0]), xytext=(-9, {50: 3, 25: -3}.get(s, 0)), textcoords="offset points", ha="right", va="center", color=INK, fontsize=9)
bx.axhline(100 * base, color=MUTED, lw=1, ls=(0, (4, 3))); bx.axvline(1, color=AXIS, lw=1)
bx.text(20, 100 * base + 1.2, "base model", color=MUTED, ha="right", va="bottom", fontsize=9)
bx.text(20, 42, "0% at 16 and above\n(tested up to 128)", color=MUTED, ha="right", va="bottom", fontsize=9)
bx.set_xscale("log", base=2); bx.set_xlim(0.13, 21); bx.set_xticks([0.25, 0.5, 1, 2, 4, 8, 16]); bx.set_xticklabels(["¼", "½", "1", "2", "4", "8", "16"])
bx.set_xlabel("multiplier c on the shared update (1 = as each LoRA carries it)"); bx.set_ylim(0, 90); bx.grid(axis="y", color=GRID, lw=1); bx.set_axisbelow(True)
bx.set_title("Scaling each shared update up or down", loc="left", fontsize=11)
fig.tight_layout(); fig.savefig(f"{OUT}/halving.png", dpi=170)
print("plot written")
