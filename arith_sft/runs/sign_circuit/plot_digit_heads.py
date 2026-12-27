"""How a's digit reaches b (3rd digit decides, G6): python digit_moving_heads.py compare_summary.txt wprobe.json"""
import json, re, sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
T = open(sys.argv[1]).read().split("\n"); s = 1010                       # k = 3 block of G6 (line 1011)
assert "residual stream of the neg prompt" in T[s]
R = {}
for l in T[s + 1:s + 18]:
    m = re.match(r"\s*h\s*(\d+)\b\s+(.*)", l)
    if m:
        v = [float(q) for q in re.findall(r"-?\d+\.\d+", m[2])]; R[int(m[1])] = v[:10]
H = [h for h in range(8, 14) if h in R]; M = np.array([R[h] for h in H])[:, [2, 3, 4, 5, 6, 7, 8]]; print(H, M)
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
fig, ax = plt.subplots(1, 3, figsize=(20, 7), gridspec_kw={"width_ratios": [1.45, 1, 1]})
a = ax[0]; a.imshow(M, cmap="Blues", vmin=0, vmax=1.1, aspect="auto")
for i in range(M.shape[0]):
    for j in range(M.shape[1]): a.text(j, i, f"{M[i, j] + 0:.2f}".replace("-0.00", "0.00"), ha="center", va="center", color="w" if M[i, j] > .6 else "#333" if M[i, j] >= .05 else "#b5bcc4", fontsize=11)
a.set_xticks(range(7), ["a's\n3rd digit", "a's\n4th digit", "minus\nsign", "b's\n1st digit", "b's\n2nd digit", "b's\n3rd digit", "b's\n4th digit"]); a.set_yticks(range(len(H)), [f"after layer {h - 1}" for h in H]); a.tick_params(length=0)
for q in a.spines.values(): q.set_visible(False)
O = "#c65a11"; row = {h: i for i, h in enumerate(H)}
def hop(h0, x0, h1, x1, t, tx, ty): 
    a.annotate("", (x1, row[h1] - .26), (x0, row[h0] + .26), arrowprops=dict(arrowstyle="-|>", color=O, lw=2)); a.text(tx, ty, t, color=O, weight="bold", ha="center", va="center", fontsize=11, bbox=dict(fc="w", ec=O, lw=.8, pad=2))
hop(8, 0, 9, 1, "8.7", .5, row[8] + .5); hop(9, 1, 10, 5, "9.11", 3.35, row[9] + .57); hop(9, 0, 10, 4, "9.11", 1.65, row[9] + .43); hop(10, 4, 11, 5, "10.2", 4.5, row[10] + .5); hop(12, 5, 13, 6, "12.8", 5.5, row[12] + .5)
a.set_title("1. Where the digit's effect sits, layer by layer", loc="left", weight="bold"); a.set_xlabel("token whose state is copied over (number = share of the sign signal that moves)")
a = ax[1]; N = [("8.7", .51, 0), ("0.11", .04, 0), ("4.2", .01, 0), ("9.11", .50, 1), ("10.2", .34, 1), ("9.13", .06, 1), ("5.3", .01, 1)]; Y = [0, 1, 2, 4, 5, 6, 7]
a.barh(Y, [n[1] for n in N], color=[O if n[1] > .3 else "#c9ced4" for n in N]); a.set_yticks(Y, ["head " + n[0] for n in N]); a.set_ylim(7.6, -1.1); a.set_xlim(0, .62)
for y, n in zip(Y, N): a.text(n[1] + .008, y, f"{n[1]:.2f}", va="center")
a.text(0, -.62, "output swapped at the token after a's 3rd digit", fontsize=10.5, color="#444", va="center"); a.text(0, 3.38, "output swapped at b's 3rd digit", fontsize=10.5, color="#444", va="center")
a.set_xlabel("share of the sign signal that moves"); a.set_title("2. Which heads carry it", loc="left", weight="bold")
a = ax[2]; pr = json.load(open(sys.argv[2]))["models"]["G6"]["3"]["logistic"]; A, P = ([pr["table"][f"{t}{l}"] for l in range(12)] for t in ("attn", "mlp")); print(np.round(A, 3), np.round(P, 3), pr["acc"], pr["gap left when removed"])
X = np.arange(12); w = .4
a.bar(X - w / 2, A, w, color=O, label="attention heads"); a.bar(X + w / 2, P, w, color="#1f5fa8", label="MLP")
for i in range(9, 12):
    a.text(i + w / 2, max(P[i], 0) + .008, f"{P[i] + 0:.2f}".replace("-0", "0"), ha="center", fontsize=10, color="#1f5fa8")
    if A[i] > .004: a.text(i - w / 2 - .06, A[i] + .008, f"{A[i]:.2f}", ha="center", fontsize=9.5, color=O)
a.set_xticks(X); a.set_xlabel("layer"); a.set_ylabel("share of the \"smaller or larger\" direction written"); a.set_ylim(-.02, .53); a.set_xlim(5.4, 11.6); assert max(map(abs, A[:6] + P[:6])) < .015; a.legend(frameon=False, loc="upper left", bbox_to_anchor=(0, .96)); a.set_title("3. Who writes the \"smaller or larger\" direction", loc="left", weight="bold")
a.text(0, 1.0, "direction found by a linear probe", transform=a.transAxes, fontsize=10.5, color="#444", va="top")
fig.suptitle("Heads carry a's digit to b; MLPs 9-11 do the comparing", fontsize=17, x=.01, ha="left")
fig.text(.01, .012, "6-step model (G6), 4-digit minus 4-digit prompts where the 3rd digit decides the sign. Panels 1 and 2: 150 pairs of prompts that differ only in a's 3rd digit; the state or head output is copied from the a < b prompt into the a > b one.\n"
         "Panel 2 shows the strongest heads at each token. Shares can overlap, so they need not add up to 1. Panel 3: logistic-regression probe for a < b at b's 3rd digit after layer 11 (100% on held-out prompts), b's own effect averaged out; layers 0-5 write at most 0.01; other heads help with the separate \"equal\" pattern.", fontsize=9.8, color="#555")
fig.tight_layout(rect=(0, .065, 1, .98)); fig.savefig("/mnt/project-files/plots/digit_moving_heads.png", dpi=140)
