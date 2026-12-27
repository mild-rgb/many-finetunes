"""Knock-outs of every head and MLP in layers 8-11, effect on LD: python knockouts_layers_8_11.py knock811.json [G6|base]"""
import json, sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
J = json.load(open(sys.argv[1])); key = sys.argv[2] if len(sys.argv) > 2 else "G6"; D = J["models"][key]; Z = D["none"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}); RED, BLU = "#c0392b", "#1f5fa8"
fig = plt.figure(figsize=(20, 9.2)); gs = fig.add_gridspec(2, 2, width_ratios=[1.5, 1], hspace=.42, wspace=.2, left=.045, right=.985, top=.86, bottom=.12)
names = lambda l: [f"{l}.{h}" for h in range(14)] + [f"MLP {l}"]
M = [np.array([[D[n][s] - Z[s] for n in names(l)] for l in range(8, 12)]) for s in (0, 1)]; V = max(np.abs(M[0]).max(), np.abs(M[1]).max())
for s, t in ((0, "a < b (the answer needs a minus sign)"), (1, "a > b (no minus sign)")):
    a = fig.add_subplot(gs[s, 0]); X = np.insert(M[s], 14, np.nan, 1); a.imshow(X, cmap="PuOr_r", vmin=-V, vmax=V, aspect="auto")
    for i in range(4):
        for j in range(16):
            if j != 14: v = X[i, j]; a.text(j, i, f"{v:+.1f}" if abs(v) >= .05 else "0", ha="center", va="center", fontsize=10.5, color="w" if abs(v) > .6 * V else "#222" if abs(v) >= .5 else "#a0a6ad")
    a.set_xticks([*range(14), 15], [*map(str, range(14)), "MLP"]); a.set_yticks(range(4), [f"layer {l}" for l in range(8, 12)]); a.tick_params(length=0); a.set_xlabel("head")
    for q in a.spines.values(): q.set_visible(False)
    a.set_title(f"{s + 1}. Change in LD when a < b" if s == 0 else f"{s + 1}. Change in LD when a > b", loc="left", weight="bold"); a.text(1, 1.03, f"normal LD {Z[s]:+.1f}", transform=a.transAxes, ha="right", fontsize=10.5, color="#444")
a = fig.add_subplot(gs[:, 1]); C = [("none", "nothing"), ("8.7", "head 8.7"), ("9.11", "head 9.11"), ("10.2", "head 10.2"), ("8.7+9.11+10.2", "those three heads"), ("all heads 8-11 but those three", "the other 53 heads"), ("all heads 8-11", "all 56 heads"),
     ("MLP 8", "MLP 8"), ("MLP 9", "MLP 9"), ("MLP 10", "MLP 10"), ("MLP 11", "MLP 11"), ("MLPs 9-11", "MLPs 9, 10 and 11"), ("all of layers 8-11", "all heads and MLPs")]
Y = [0, 1.4, 2.4, 3.4, 4.4, 5.4, 6.4, 7.8, 8.8, 9.8, 10.8, 11.8, 13.2]; xs = [D[c][i] for c, _ in C for i in (0, 1)]; right = max(max(xs), 0) + .12 * (max(xs) - min(xs))
for y, (c, n) in zip(Y, C):
    p, q = D[c][0], D[c][1]; a.plot([p, q], [y, y], color="#c9ced4", lw=5, solid_capstyle="round", zorder=1); a.scatter([p], [y], s=95, color=RED, zorder=3); a.scatter([q], [y], s=95, color=BLU, zorder=3); a.text(right, y, f"{p - q:.1f}", va="center", ha="center", weight="bold")
a.text(right, -1, "gap", ha="center", va="center", weight="bold"); a.axvline(0, color="#333", lw=1, ls="--", zorder=0); a.text(-.1, 14.1, "\"-\" is written right of this line", ha="right", va="center", fontsize=9.5, color="#333")
a.set_yticks(Y, [n for _, n in C]); a.set_ylim(14.5, -1.6); a.set_xlabel("average LD (\"-\" logit minus best digit logit)"); a.set_xlim(min(xs) - .05 * (max(xs) - min(xs)), right + .07 * (max(xs) - min(xs))); a.text(-.012, -1, "knocked out", transform=a.get_yaxis_transform(), ha="right", va="center", weight="bold"); a.scatter([], [], color=RED, s=95, label="a < b"); a.scatter([], [], color=BLU, s=95, label="a > b"); a.legend(frameon=False, ncol=2, loc="lower left", bbox_to_anchor=(-.01, 1.0)); a.set_title("3. The two groups before and after\n", loc="left", weight="bold", y=1.03)
fig.suptitle("Knocking out heads and MLPs in layers 8-11", fontsize=17, x=.01, ha="left", y=.975)
fig.text(.01, .02, f"{'6-step model (G6)' if key == 'G6' else 'Base model'}, {J['n']:,} prompts of 4 digits minus 4 digits (first differing digit 1st to 4th, equally often). A knock-out replaces the part's output, at every token, with its average over all prompts.\n"
         "Standard errors of the changes in panels 1 and 2 are at most " + f"{max(D[n][i] for l in range(8, 12) for n in names(l) for i in (4, 5)):.2f}. \"Gap\" = LD for a < b minus LD for a > b: how well the model tells the two apart.", fontsize=9.8, color="#555")
fig.savefig(f"/mnt/project-files/plots/knockouts_layers_8_11{'' if key == 'G6' else '_base'}.png", dpi=140)
