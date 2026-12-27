"""The mod-10 clock at b's digits (stage cmp, 6-step model): python clock_layers_8_11.py cmp.json   (cmp.json: HF sign_circuit/cmp.json)
Clock panels: the two clock directions are fitted on prompts where a's digit is even and the points shown are from prompts where it is odd."""
import json, sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = json.load(open(sys.argv[1]))["models"]["G6"]["cell"]; OUT = "/mnt/project-files/plots/"
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False})
x, y = np.meshgrid(np.arange(10), np.arange(10), indexing="ij")
def prep(R, rows):          # remove b's own digit, then the "equal" and "smaller or larger" patterns
    f = R.reshape(10, 10, -1)[rows]; f = (f - f.mean(0)).reshape(-1, R.shape[-1]); dl = (y - x)[rows]
    t = [(dl == 0).astype(float), np.sign(dl).astype(float)]; Q, _ = np.linalg.qr(np.stack([(v - v.mean(0)).ravel() for v in t]).T)
    return f - Q @ (Q.T @ f), dl.ravel()
wave = lambda dl: np.stack([np.cos(2 * np.pi * dl / 10), np.sin(2 * np.pi * dl / 10)]).T
def clock(R, fit=np.arange(0, 10, 2), show=np.arange(1, 10, 2)):
    f, dl = prep(R, fit); B = np.linalg.lstsq(wave(dl), f, rcond=None)[0]; q, _ = np.linalg.qr(B.T); A = q.T @ B.T
    g, dt = prep(R, show); p = g @ q @ np.linalg.inv(A).T; M = np.stack([p[(dt % 10) == r].mean(0) for r in range(10)])
    e = (np.degrees(np.arctan2(M[:, 1], M[:, 0])) - 36 * np.arange(10) + 180) % 360 - 180; return M, np.abs(e[1:]).mean()
sc = lambda k, h: np.array(C[k]["layers"][str(h)]["sc"])
err = {h: [clock(sc(k, h))[1] for k in "234"] for h in range(9, 13)}; print("mean angle error by hN, digits 2-4:", {h: np.round(v, 1).tolist() for h, v in err.items()})
fig, ax = plt.subplots(1, 4, figsize=(20, 5.6), gridspec_kw={"width_ratios": [1, 1, 1.25, 1.25]}); cm = plt.cm.twilight_shifted(np.linspace(.08, .92, 10))
for a, h, t in ((ax[0], 9, "Before layer 9: no clock"), (ax[1], 10, "After layer 9: a clock")):
    M, e = clock(sc("3", h)); th = np.linspace(0, 2 * np.pi, 200); a.plot(np.cos(th), np.sin(th), color="#cccccc", lw=1)
    for r in range(1, 10):
        a.plot(*[[0, v] for v in M[r]], color=cm[r], lw=1, alpha=.5); a.scatter(*M[r], s=430, color=cm[r], zorder=3); a.text(*M[r], str(r), color="w", ha="center", va="center", weight="bold", zorder=4)
        a.text(1.62 * np.cos(2 * np.pi * r / 10), 1.62 * np.sin(2 * np.pi * r / 10), str(r), color="#aaaaaa", ha="center", va="center", fontsize=9)
    L = 2.35; a.set_xlim(-L, L); a.set_ylim(-L, L); a.set_aspect("equal"); a.axis("off"); a.set_title(t, loc="left", weight="bold")
    a.text(.5, -.02, f"average angle error {e:.0f}° (chance 90°)", transform=a.transAxes, ha="center", fontsize=10.5, color="#444")
H = list(range(4, 13)); S = {"eq": [], "st": [], "ck": []}
for h in H:
    l = C["3"]["layers"][str(h)]["tpl"]; S["eq"].append(l["eq"][1]); S["st"].append(l["step"][1]); f, dl = prep(sc("3", h), np.arange(10)); W = wave(dl); W = W - W.mean(0); q, _ = np.linalg.qr(W); S["ck"].append(((q.T @ f) ** 2).sum() / 100)
print("sizes at h", H, {k: np.round(v, 2).tolist() for k, v in S.items()})
for k, n, c in (("eq", '"equal"', "#8a8a8a"), ("st", '"smaller or larger"', "#d9822b"), ("ck", "clock", "#1f5fa8")): ax[2].plot([h - 1 for h in H], S[k], marker="o", lw=2, color=c); ax[2].text(11.15, S[k][-1] + {"eq": 0, "st": .1, "ck": -.1}[k], n, color=c, va="center", weight="bold")
ax[2].axvspan(8.5, 11.4, color="#f2e3c9", zorder=0, alpha=.7); ax[2].set_xticks(range(3, 12)); ax[2].set_xlim(2.8, 14.4); ax[2].set_ylim(0, 4.7); ax[2].set_xlabel("after layer"); ax[2].set_ylabel("size of the pattern at b's 3rd digit"); ax[2].set_title("All three patterns grow in layers 9-11", loc="left", weight="bold")
U = {'"smaller or larger"': ([.46, .34, .22], "#d9822b"), "clock": ([1.01, .99, .97], "#1f5fa8"), "random": ([1, 1, 1], "#bbbbbb")}; w = .27          # compare_stage.md section 4
for i, (n, (v, c)) in enumerate(U.items()):
    ax[3].bar([p + (i - 1) * w for p in range(3)], v, w * .92, color=c, label=n)
    for p, q in enumerate(v): ax[3].text(p + (i - 1) * w, q + .015, f"{q:.2f}", ha="center", fontsize=9.5)
ax[3].set_xticks(range(3), ["2nd digit", "3rd digit", "4th digit"]); ax[3].set_xlabel("which digit decides a < b"); ax[3].set_ylabel("share of the sign signal left"); ax[3].set_ylim(0, 1.32); ax[3].legend(title="pattern removed", ncol=3, frameon=False, fontsize=9.5, loc="upper center"); ax[3].set_title("The sign does not use the clock", loc="left", weight="bold")
fig.suptitle("A mod-10 clock at b's digits: position on the circle = (b's digit - a's digit) mod 10", fontsize=16, x=.01, ha="left")
fig.text(.01, .012, "6-step model (G6), 4-digit minus 4-digit prompts, b's 3rd digit unless noted. Clock directions fitted on prompts where a's digit is even, points shown from prompts where it is odd. Grey numbers: where a perfect clock would put each point.\n"
         'The "equal" and "smaller or larger" patterns are taken out first, so a difference of 0 (equal digits) has no point.', fontsize=9.5, color="#555")
fig.tight_layout(rect=(0, .07, 1, .97)); fig.savefig(OUT + "clock_layers_8_11.png", dpi=140)
# ---- the digit MLPs: numbers from arith_sft/runs/mlp_trig/README.md (base model, tens digit, a > b)
fig, ax = plt.subplots(1, 2, figsize=(14.5, 5.4), gridspec_kw={"width_ratios": [1, 1.1]}); X = range(16, 23)
ck = [.01, .05, .05, .14, .45, .75, .59]; sp = [.98, .93, .89, .73, .43, .16, .27]
ax[0].bar(X, sp, .7, color="#d5d9de", label="the two digits, separately"); ax[0].bar(X, ck, .7, bottom=sp, color="#1f5fa8", label="clock: (a's digit - b's digit) mod 10")
for i, c, s in zip(X, ck, sp): ax[0].text(i, s + c + .012, f"{c:.2f}", ha="center", color="#1f5fa8", weight="bold", fontsize=10)
ax[0].set_ylim(0, 1.24); ax[0].set_yticks(np.arange(0, 1.01, .2)); ax[0].set_xticks(list(X)); ax[0].set_xlabel("MLP in layer"); ax[0].set_ylabel("share of what the MLP writes"); ax[0].legend(frameon=False, loc="upper left", ncol=2, fontsize=9.5); ax[0].set_title("The answer digit turns into a clock in MLPs 19-21", loc="left", weight="bold")
N = ["nothing", "all but the digits\nand the clock", "wave 3", "wave 4", "wave 2", "parity\n(wave 5)", "wave 1", "whole clock"]; V = [.881, .880, .814, .819, .487, .437, .327, .007]
ax[1].barh(range(len(N)), V, color=["#8a8a8a"] * 2 + ["#a9c8ea"] * 2 + ["#5b93d1"] * 3 + ["#1f5fa8"]); ax[1].set_yticks(range(len(N)), N); ax[1].invert_yaxis(); ax[1].set_xlim(0, 1)
for i, q in enumerate(V): ax[1].text(q + .01, i, f"{100 * q:.1f}%", va="center", fontsize=10)
ax[1].set_xticks(np.arange(0, 1.01, .2), [f"{t}%" for t in range(0, 101, 20)]); ax[1].set_xlabel("answer digits still right"); ax[1].set_ylabel("removed from MLPs 16-22"); ax[1].set_title("Remove the clock and the digit is lost", loc="left", weight="bold")
fig.suptitle("Where the clock is used: writing the answer digit", fontsize=16, x=.01, ha="left"); fig.text(.01, .012, "Base model, tens digit of 4-digit subtractions with a positive answer. Wave k goes round k times per 10. The 50-step model gives the same picture.", fontsize=9.5, color="#555")
fig.tight_layout(rect=(0, .04, 1, .97)); fig.savefig(OUT + "clock_answer_digit.png", dpi=140)
