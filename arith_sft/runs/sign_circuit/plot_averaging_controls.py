"""Controls for the averaging method (G6, b's 3rd digit): python averaging_controls.py avgctrl.json cmp.json"""
import json, re, sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
K = "3"; O = json.load(open(sys.argv[1]))["models"]["G6"][K]; C = json.load(open(sys.argv[2]))["models"]["G6"]["cell"][K]["layers"]
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}); REAL, CLK, BAD, LT = "#d9822b", "#1f5fa8", "#8a8a8a", "#d5d9de"
G = {}; [G.setdefault(re.sub(r" \d+$", "", n) if n.startswith(("random", "shuffled")) else n, []).append(v) for n, v in O.items()]
sel = [("equal", "equal", REAL), ("smaller or larger", "smaller or larger", REAL), ("clock base 10", "clock, base 10", CLK), ("clock base 8", "clock, base 8", CLK), ("a+b > 9", "a + b is over 9", BAD), ("a is prime", "a's digit is prime", BAD), ("a*b divisible by 3", "a x b divides by 3", BAD), ("clock of a+b, base 10", "clock of a + b, base 10", BAD), ("shuffled digits", "shuffled digits (20)", BAD), ("random +1/-1", "coin flips (20)", BAD)]
m = lambda n, c: np.mean([v[c] for v in G[n]]); fig, ax = plt.subplots(2, 2, figsize=(17, 12.5)); Y = np.arange(len(sel)); h = .38
def spread(a, y, n, c):
    v = [q[c] for q in G[n]]
    if len(v) > 1: a.plot([min(v), max(v)], [y, y], color="#333", lw=1.2, zorder=4)
a = ax[0, 0]
for y, (n, t, c) in zip(Y, sel):
    a.barh(y - h / 2, m(n, "r fitted pairs"), h * .94, color=LT); a.barh(y + h / 2, m(n, "r new pairs"), h * .94, color=c); spread(a, y + h / 2, n, "r new pairs"); a.text(1.06, y + h / 2, f"{m(n, 'r new pairs'):.2f}".replace("-0.00", "0.00"), va="center", ha="center", color=c, weight="bold"); a.text(1.06, y - h / 2, f"{m(n, 'r fitted pairs'):.2f}", va="center", ha="center", color="#888")
a.set_yticks(Y, [t for _, t, _ in sel]); a.invert_yaxis(); a.axvline(0, color="#333", lw=.8); a.set_xlim(-.3, 1.12); a.set_xlabel("how well the direction gives back the label (1 = perfectly)"); a.set_title("1. Nonsense labels fail on digit pairs they were not fitted on", loc="left", weight="bold")
a.barh([-9], [0], color=LT, label="pairs used to fit"); a.barh([-9], [0], color="#555", label="new pairs"); a.set_ylim(len(sel) - .4, -1.1); a.legend(frameon=False, ncol=2, loc="upper left", bbox_to_anchor=(.18, 1.01))
a = ax[0, 1]; B = [6, 7, 8, 9, 10, 11, 12, 14]; X = np.arange(len(B)); s1 = [m(f"clock base {b}", "share") for b in B]; s2 = [G[f"clock base {b}"][0]["share after equal, step, clock 10"] or 0 for b in B]
a.bar(X - .2, s1, .38, color=["#1f5fa8" if b == 10 else "#a9c8ea" for b in B], label="tested on its own"); a.bar(X + .2, s2, .38, color="#c0392b", label="extra, once equal, smaller or larger and the base-10 clock are out")
for i, (p, q) in enumerate(zip(s1, s2)): a.text(i - .2, p + .006, f"{p:.2f}", ha="center", fontsize=10); (B[i] != 10) and a.text(i + .2, q + .006, f"{q:.2f}", ha="center", fontsize=10, color="#c0392b")
a.set_xticks(X, B); a.set_xlabel("base of the clock"); a.set_ylabel("share of the table explained"); a.set_ylim(0, .62); a.legend(frameon=False, loc="upper left"); a.set_title("2. A base-8 clock is \"found\" too, because it overlaps with base 10", loc="left", weight="bold")
a = ax[1, 0]; x, y_ = np.meshgrid(np.arange(10), np.arange(10), indexing="ij"); d = y_ - x; Q = np.linalg.qr(np.stack([(t - t.mean(0)).ravel() for t in ((d == 0) * 1., np.sign(d) * 1.)], 1))[0]; P = list(range(6, 15))
for hh, c, t in (("10", CLK, "after layer 9"), ("12", "#7fb0de", "after layer 11")):
    R = np.array(C[hh]["sc"]); F = (R - Q @ (Q.T @ R)).reshape(10, 10, -1); V = {r: F[d == r].mean(0) for r in range(-9, 10) if r}; cos = lambda u, v: u @ v / np.linalg.norm(u) / np.linalg.norm(v)
    w = [np.mean([cos(V[r], V[r - p]) for r in range(1, 10) if r - p in V]) for p in P]; a.plot(P, w, marker="o", color=c, lw=2, label=t); print(hh, dict(zip(P, np.round(w, 2))))
    a.text(10, w[P.index(10)] + (.05 if hh == "10" else -.1), f"{w[P.index(10)]:.2f}", ha="center", color=c, weight="bold"); a.text(8, w[P.index(8)] + (.05 if hh == "10" else -.1), f"{w[P.index(8)]:.2f}", ha="center", color=c, weight="bold")
a.axhline(0, color="#333", lw=.8); a.set_ylim(-.65, 1); a.set_xticks(P); a.set_xlabel("base tested"); a.set_ylabel("similarity of a difference r and r - base"); a.legend(frameon=False, loc="upper right"); a.set_title("3. Base 10 wraps round best", loc="left", weight="bold")
a = ax[1, 1]
for y, (n, t, c) in zip(Y, sel):
    a.barh(y - h / 2, m(n, "gap left"), h * .94, color=LT); spread(a, y - h / 2, n, "gap left"); a.text(1.17, y - h / 2, f"{m(n, 'gap left'):.2f}", va="center", ha="center", color="#888")
    if n != "smaller or larger": a.barh(y + h / 2, m(n, "gap left, step kept"), h * .94, color=c); spread(a, y + h / 2, n, "gap left, step kept"); a.text(1.17, y + h / 2, f"{m(n, 'gap left, step kept'):.2f}", va="center", ha="center", color=c, weight="bold")
a.set_yticks(Y, [t for _, t, _ in sel]); a.plot([1, 1], [-.45, len(sel) - .4], color="#333", lw=.8, ls="--"); a.set_xlim(0, 1.24); a.set_xticks(np.arange(0, 1.01, .2)); a.set_xlabel("share of the sign signal left after removing the direction (1 = no effect)"); a.set_title("4. Removing nonsense hurts only through \"smaller or larger\"", loc="left", weight="bold")
a.barh([-9], [0], color=LT, label="direction as found"); a.barh([-9], [0], color="#555", label="with \"smaller or larger\" taken out of it first"); a.set_ylim(len(sel) - .4, -1.7); a.legend(frameon=False, ncol=1, loc="upper left", bbox_to_anchor=(.0, 1.02), fontsize=10)
fig.suptitle("Does the averaging method find a direction for anything?", fontsize=17, x=.01, ha="left")
fig.text(.01, .008, "6-step model (G6), state at b's 3rd digit after layer 11 unless noted. Black lines: lowest to highest of 20 random versions. Panels 1, 2 and 4: 13,200 new prompts, directions fitted on one half; shares and removals are measured with the other half.\n"
         "Panel 1: 40 random splits of the 100 digit pairs into halves. Panel 3: the \"equal\" and \"smaller or larger\" patterns are taken out first; saved averages from the original run.", fontsize=9.8, color="#555")
fig.tight_layout(rect=(0, .04, 1, .98), h_pad=2.5, w_pad=3); fig.savefig("/mnt/project-files/plots/averaging_controls.png", dpi=130)
