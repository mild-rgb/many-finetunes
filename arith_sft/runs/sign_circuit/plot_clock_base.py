"""Measure the clock's base instead of assuming one: python clock_base_measured.py cmp.json   (cmp.json: HF sign_circuit/cmp.json)"""
import json, sys, numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
C = json.load(open(sys.argv[1]))["models"]; x, y = np.meshgrid(np.arange(10), np.arange(10), indexing="ij"); d = y - x; D = np.arange(-9, 10); RUNS = [(m, k) for m in ("G6", "base") for k in "234"]
def profile(F):                 # average state for each difference b - a, b's own effect and the overall mean removed; no pattern taken out, no base assumed
    F = np.asarray(F).reshape(10, 10, -1); F = F - F.mean(0); v = np.stack([F[d == r].mean(0) for r in D]); return v - v.mean(0)
real = lambda m, k, h: profile(C[m]["cell"][k]["layers"][str(h)]["sc"])
def similarity(v): u = v / np.linalg.norm(v, axis=1, keepdims=True); S = u @ u.T; return np.array([np.diag(S, s).mean() for s in range(1, 15)])
def turn(v, r=5):               # least-squares map from the state at difference n to the state at n + 1 (r main directions): size and angle of its strongest rotation
    Z = v @ np.linalg.svd(v, full_matrices=False)[2][:r].T; e = np.linalg.eigvals(np.linalg.lstsq(Z[:-1], Z[1:], rcond=None)[0]); e = e[e.imag > 1e-6]; e = e[np.argmax(abs(e))]; return abs(e), np.degrees(np.angle(e))
plt.rcParams.update({"font.size": 11, "axes.spines.top": False, "axes.spines.right": False}); BLU = "#1f5fa8"; fig, ax = plt.subplots(1, 2, figsize=(16.5, 6.6), gridspec_kw={"width_ratios": [1.35, 1]}); X = np.arange(1, 15)
a = ax[0]; A = np.array([similarity(real(m, k, 10)) for m, k in RUNS]); B = np.array([similarity(real(m, k, 9)) for m, k in RUNS])
for v in A: a.plot(X, v, color=BLU, lw=1, alpha=.25)
a.plot(X, B.mean(0), color="#9aa1a9", lw=2, marker="o", ms=5, label="after layer 8 (average)"); a.plot(X, A.mean(0), color=BLU, lw=2.5, marker="o", label="after layer 9 (average; thin lines: each case)")
for s in (1, 5, 10): a.text(s, A.mean(0)[s - 1] + (.13 if s != 5 else -.17), f"{A.mean(0)[s - 1]:.2f}", ha="center", color=BLU, weight="bold")
a.axhline(0, color="#333", lw=.8); a.set_xticks(X); a.set_ylim(-1.05, 1.5); a.set_yticks(np.arange(-1, 1.1, .5)); a.set_xlabel("how far apart the two differences are"); a.set_ylabel("average cosine similarity of their states"); a.legend(frameon=False, loc="upper right", bbox_to_anchor=(1, 1.03)); a.set_title("1. States 10 apart look the most alike", loc="left", weight="bold")
a = ax[1]; T = [turn(real(m, k, 10)) for m, k in RUNS]; print("model: size, angle, base", [(m, k, round(s, 2), round(g, 1), round(360 / g, 2)) for (m, k), (s, g) in zip(RUNS, T)])
rng = np.random.default_rng(0); E = np.linalg.qr(rng.standard_normal((60, 60)))[0]
def fake(P):                    # made-up states: equal + smaller or larger + odd/even + a clock of base P + noise
    F = 2.0 * (d == 0)[..., None] * E[0] + np.sign(d)[..., None] * E[1] + np.cos(2 * np.pi * d / P)[..., None] * E[2] + np.sin(2 * np.pi * d / P)[..., None] * E[3] + .6 * np.cos(np.pi * d)[..., None] * E[4]
    return profile(F + .3 * rng.standard_normal(F.shape) / np.sqrt(60))
Ps = [7, 8, 9, 10, 11, 12]; FK = {P: [360 / turn(fake(P))[1] for _ in range(6)] for P in Ps}; print("made-up:", {P: np.round(v, 2).tolist() for P, v in FK.items()})
a.plot([6.5, 12.5], [6.5, 12.5], color="#cccccc", lw=1, ls="--", zorder=0)
for P, v in FK.items(): a.scatter(P + np.linspace(-.1, .1, 6), v, color="#9aa1a9", s=40, label="made-up states with a known base" if P == 7 else None)
a.axvspan(13.2, 14.8, color="#eaf1f9", zorder=0); a.scatter(14 + np.linspace(-.35, .35, 6), [360 / g for _, g in T], color=BLU, s=60, label="the real model (3 digits x 2 models)", zorder=3); a.text(14, np.max([360 / g for _, g in T]) + .35, f"{min(360 / g for _, g in T):.1f}-{max(360 / g for _, g in T):.1f}", ha="center", color=BLU, weight="bold")
a.set_xticks(Ps + [14], [str(p) for p in Ps] + ["real\nmodel"]); a.set_yticks(range(6, 15)); a.set_ylim(6.2, 14.4); a.set_xlabel("true base"); a.set_ylabel("measured base = 360° / turn per step"); a.legend(frameon=False, loc="upper left"); a.set_title("2. Each step of 1 turns the state by 36°", loc="left", weight="bold")
fig.suptitle("Measuring the clock's base without choosing one", fontsize=16.5, x=.01, ha="left")
fig.text(.01, .012, "Average state at b's 2nd, 3rd and 4th digit for each difference b - a (-9 to 9), in G6 and the base model. No pattern was taken out first. Panel 2: after layer 9, the best single map from each difference to the next,\nfitted in the 5 main directions; its strongest rotation gives the turn per step. The model also has an odd/even part that flips at every step.", fontsize=9.8, color="#555")
fig.tight_layout(rect=(0, .065, 1, .98), w_pad=3); fig.savefig("/mnt/project-files/plots/clock_base_measured.png", dpi=140)
