"""Plain process diagram for the base-10 clock, step 4 drawn from data (G6, 3rd digit, after layer 9). usage: python clock_process_plain.py cmp.json"""
import json, sys, numpy as np, matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, Rectangle
plt.rcParams.update({"font.family": "Inter", "font.size": 11}); INK, MUT, BLUE = "#1f2430", "#69707d", "#1f5fae"
F = np.asarray(json.load(open(sys.argv[1]))["models"]["G6"]["cell"]["3"]["layers"]["10"]["sc"]).reshape(10, 10, -1); V = (F - F.mean(0)).reshape(100, -1)
P = [((a, b), (a, b + 1)) for a in range(10) for b in range(9)] + [((a, b), (a - 1, b)) for a in range(1, 10) for b in range(10)]
I, J = (np.array([p[i][0] * 10 + p[i][1] for p in P]) for i in (0, 1)); Z = V @ np.linalg.svd(V, full_matrices=False)[2][:5].T
e, W = np.linalg.eig(np.linalg.lstsq(Z[I], Z[J], rcond=None)[0]); S = Z @ W; d = np.array([b - a for a in range(10) for b in range(10)]); D = np.arange(-9, 10)
m = lambda i: np.array([S[d == n, i].mean() for n in D])
eq = (d == 0) * 1.; real = [i for i in range(5) if abs(e[i].imag) < 1e-9]; ck = max((i for i in range(5) if e[i].imag > 1e-9), key=lambda i: abs(e[i]))
fl = min(real, key=lambda i: e[i].real); eqi = max((i for i in real if i != fl), key=lambda i: abs(np.corrcoef(S[:, i].real, eq)[0, 1]))
print("clock", abs(e[ck]), np.degrees(np.angle(e[ck])), "flip", e[fl], "equal", e[eqi], np.corrcoef(S[:, eqi].real, eq)[0, 1])
fig = plt.figure(figsize=(15, 10.2), facecolor="white"); bg = fig.add_axes([0, 0, 1, 1]); bg.set(xlim=(0, 15), ylim=(0, 10.2)); bg.axis("off")
t = lambda x, y, s, **k: bg.text(x, y, s, **{"color": INK, "ha": "center", "va": "center", **k})
def box(x, y, w, h, n, title): bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=.12", fc="#f6f8fb", ec="#d5dbe5", lw=1.2)); t(x + .25, y + h - .35, f"{n}. {title}", ha="left", fontsize=14.5, weight="bold")
arr = lambda x1, y1, x2, y2: bg.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="-|>", lw=2, color=INK, mutation_scale=18, shrinkA=0, shrinkB=0))
t(.4, 9.8, "How the base-10 clock was found", ha="left", fontsize=21, weight="bold")
Y, h = 5.35, 4.05; box(.4, Y, 4.4, h, 1, "Record the model's states"); box(5.3, Y, 4.4, h, 2, "Average each digit pair"); box(10.2, Y, 4.4, h, 3, "Fit one map for a step of 1"); arr(4.85, 7.4, 5.25, 7.4); arr(9.75, 7.4, 10.15, 7.4)
x0, cw = 1.25, .158
for k, c in ((10, "#c9dcf5"), (15, "#ffdf8a")): bg.add_patch(Rectangle((x0 + k * cw, 8.13), cw, .4, fc=c, ec="none"))
for k, c in enumerate("what is 5273-5218"): t(x0 + (k + .5) * cw, 8.33, c, family="JetBrains Mono", fontsize=15)
t(x0 + 10.5 * cw, 7.93, "a's digit", fontsize=9.5, color=MUT); t(x0 + 15.5 * cw, 7.93, "b's digit", fontsize=9.5, color=MUT)
arr(x0 + 15.5 * cw, 7.8, x0 + 15.5 * cw, 7.42); bg.add_patch(FancyBboxPatch((1.2, 6.92), 2.95, .45, boxstyle="round,pad=0,rounding_size=.08", fc="white", ec=INK, lw=1.3)); t(2.675, 7.145, "state after layer 9", fontsize=12)
t(2.6, 5.88, "Run many subtractions and save the\nstate at one of b's digits", linespacing=1.5, fontsize=12)
ax = fig.add_axes([6.5 / 15, 6.5 / 10.2, 1.9 / 15, 1.9 / 10.2]); ax.imshow(np.subtract.outer(np.arange(10), np.arange(10)) * -1, cmap="RdBu_r", vmin=-14, vmax=14); ax.set_xticks(range(10)); ax.set_yticks(range(10)); ax.tick_params(length=0, labelsize=8.5, labeltop=True, labelbottom=False, pad=1); ax.set_ylabel("a's digit", fontsize=10); ax.set_xlabel("b's digit", fontsize=10); ax.xaxis.set_label_position("top")
for s in ax.spines.values(): s.set_visible(False)
ax.set_xticks(np.arange(-.5, 10), minor=True); ax.set_yticks(np.arange(-.5, 10), minor=True); ax.grid(which="minor", color="white", lw=1.2); ax.tick_params(which="minor", length=0)
ax.add_patch(Rectangle((.5, 6.5), 1, 1, fill=False, ec=INK, lw=2, zorder=9)); t(9.08, 7.45, "shade =\nb − a", fontsize=9.5, color=MUT)
t(7.5, 5.88, "100 average states. Subtract the average\nfor each b digit, then reduce with PCA", linespacing=1.5, fontsize=12)
for x, s in ((11.15, "state at\nb − a = n"), (13.65, "state at\nb − a = n + 1")): bg.add_patch(FancyBboxPatch((x - .68, 7.35), 1.36, .85, boxstyle="round,pad=0,rounding_size=.08", fc="white", ec=INK, lw=1.3)); t(x, 7.775, s, fontsize=11, linespacing=1.4)
arr(11.87, 7.775, 12.93, 7.775); t(12.4, 8.02, "× M", fontsize=15, weight="bold", color=BLUE)
t(12.4, 6.95, "M is one matrix, fitted to all 180 steps\n(b up by 1, or a down by 1)", fontsize=11, color=MUT, linespacing=1.5); t(12.4, 5.88, "One linear map takes each state to\n(nearly) the next one", linespacing=1.5, fontsize=12)
box(.4, .3, 14.2, 4.6, 4, "Split the map into its parts (eigendecomposition) and read each one"); arr(12.4, 5.3, 12.4, 4.95)
def head(x, a, b): t(x, 4.02, a, fontsize=13, weight="bold", color=BLUE); t(x, .62, b, fontsize=12)
head(2.75, "Turns about 36° per step", "Base-10 clock: a full circle in 10 steps"); head(7.5, "Strongest at a difference of 0", "Are the two digits equal?"); head(12.25, "Flips at every step", "Is the difference odd or even?")
ax = fig.add_axes([1.35 / 15, .95 / 10.2, 2.8 / 15, 2.8 / 10.2]); z = m(ck); z = z / np.abs(z).max(); z = z * np.exp(-1j * np.angle(z[9])); z = z if e[ck].imag > 0 else z.conj(); px, py = z.imag, z.real
th = np.linspace(0, 7, 200); ax.plot(np.cos(th) * np.abs(z[9:]).mean(), np.sin(th) * np.abs(z[9:]).mean(), color="#d5dbe5", lw=1.2); ax.plot(px[9:], py[9:], "-", color=BLUE, lw=1.4, alpha=.5); ax.scatter(px[9:], py[9:], s=250, color=BLUE, zorder=3)
for i in range(9, 19): ax.text(px[i], py[i], D[i], color="white", ha="center", va="center", fontsize=10.5, weight="bold", zorder=4)
ax.set(xlim=(-1.2, 1.2), ylim=(-1.2, 1.2), aspect="equal"); ax.axis("off"); ax.text(0, 0, "difference\n0 to 9", ha="center", va="center", fontsize=9.5, color=MUT)
for x, i, c in ((5.75, eqi, None), (10.5, fl, None)):
    v = m(i).real; v = v / np.abs(v).max(); v = v * np.sign(v[9]); ax = fig.add_axes([x / 15, 1.35 / 10.2, 3.5 / 15, 2.3 / 10.2]); ax.bar(D, v, color=[BLUE if q > 0 else "#a9b4c4" for q in v], width=.75); ax.axhline(0, color=INK, lw=1); ax.set_ylim(-1.1, 1.1); ax.set_xticks(range(-9, 10, 3)); ax.set_xticklabels([str(q).replace("-", "−") for q in range(-9, 10, 3)]); ax.set_yticks([]); ax.set_xlabel("difference (b − a)", fontsize=10, color=MUT); ax.set_ylabel("signal", fontsize=10, color=MUT); [s.set_visible(False) for s in ax.spines.values()]; ax.tick_params(length=0); print(np.round(v, 2))
t(.4, .13, "Step 4 shows measured data: the average of each part for each difference, at b's 3rd digit after layer 9, in the 6-step model. Bars are scaled to a maximum of 1.", ha="left", fontsize=9.5, color=MUT)
fig.savefig("/mnt/project-files/plots/clock_process_plain.png", dpi=200)
