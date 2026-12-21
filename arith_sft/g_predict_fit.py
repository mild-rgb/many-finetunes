"""Fit predictors of the next G from the statistics file of g_predict.py, pick one, and write the specs for its "apply" stage.

A predictor (see g_predict.py) gives the G one doubling of the step count later as
    next = sum_j [ U diag(c_1j .. c_kj) U^T + c_rest,j (I - U U^T) ] Y_j ,   j = 1 .. p   (Y_1 newest, U = top-k output modes of Y_1)
A configuration is (p lags, k modes, how the coefficients are shared: global / type / layer / module, shrinkage lam towards
the global coefficients). The coefficients are the least-squares solution over the training transitions, with every inner
product taken between even-seed and odd-seed means (so noise in the G's does not bias the fit), each transition weighted
by 1 / |G_target|^2.

Folds, with step counts 3, 6, 12, 25, 50 (indices 0..4):
  val25   fit on targets <= 12, score on 25     (only used to choose a configuration without looking at 50)
  test50  fit on targets <= 25, score on 50     (the experiment the person asked for)
  final   fit on targets <= 50                  (used to predict 100 and 200 by applying the predictor once and twice)
Score: cosine with the target, and skill = 1 - |prediction - target|^2 / |previous G - target|^2 (0 = no better than
"the next G equals the newest one", 1 = perfect). Both noise-corrected.

Usage: python g_predict_fit.py MODESTATS.json OUTDIR [MODESTATS_WITH_200.json]     writes OUTDIR/specs.json, fit.json, fit_table.txt
"""
import sys, json, itertools
import numpy as np

def load(f):
    d = json.load(open(f)); L = len(d["steps"]); K = d["K"]
    Cu = np.array(d["C"])                                       # [mod, basis, K+1, pairs]
    C = np.zeros(Cu.shape[:3] + (L, L))
    for pi, (a, b) in enumerate(d["pairs"]): C[..., a, b] = C[..., b, a] = Cu[..., pi]
    return d["steps"], d["names"], K, C
TYPE = lambda n: n.split(".")[-1].replace("_proj", ""); LAYER = lambda n: int(n.split(".")[1])
KEY = {"global": lambda n: "all", "type": TYPE, "layer": lambda n: str(LAYER(n)), "module": lambda n: n}

class Fit:
    def __init__(self, steps, names, K, C):
        self.steps, self.names, self.K, self.C = steps, names, K, C
        self.GG = C[:, 0, K].sum(0)                              # total noise-corrected Gram between the G's
        self.groups = {by: {} for by in KEY}
        for by, f in KEY.items():
            for i, n in enumerate(names): self.groups[by].setdefault(f(n), []).append(i)
    def cm(self, b, k):
        """[mod, k+1, L, L]: Gram inside each of the top-k modes of basis b, then in the rest."""
        top = self.C[:, b, :k]; rest = self.C[:, b, self.K] - top.sum(1)
        return np.concatenate([top, rest[:, None]], 1)
    def fit(self, p, k, by, lam, targets, parent=None, h=1):
        """Coefficients {group: [k+1][p]} from the transitions onto `targets` (indices). The inputs of target t are the G's
        t-h, t-h-1, ..: h = 1 predicts one doubling ahead, h = 2 two doublings ahead in one go ("direct")."""
        targets = [t for t in targets if t - h - (p - 1) >= 0]
        if not targets: return None
        if by != "global" and parent is None: parent = self.fit(p, k, "global", 0, targets, h=h)["all"]
        A = {g: np.zeros((k + 1, p, p)) for g in self.groups[by]}; B = {g: np.zeros((k + 1, p)) for g in self.groups[by]}
        for t in targets:
            lags = [t - h - j for j in range(p)]; M = self.cm(t - h, k) / self.GG[t, t]
            for g, idx in self.groups[by].items():
                S = M[idx].sum(0); A[g] += S[:, lags][:, :, lags]; B[g] += S[:, lags, t]
        coef = {}
        for g in A:
            c = np.zeros((k + 1, p))
            for i in range(k + 1):
                s = np.trace(A[g][i]) / p; par = parent[i] if parent is not None else np.zeros(p)
                if s <= 0: c[i] = par; continue
                c[i] = np.linalg.solve(A[g][i] + (lam + 1e-6) * s * np.eye(p), B[g][i] + lam * s * np.asarray(par))
            coef[g] = c
        return coef
    def score1(self, coef, by, t, h=1):
        """Prediction of target index t from the G's t-h, t-h-1, ..: cosine, skill (against G at t-h), size ratio."""
        k, p = next(iter(coef.values())).shape; k -= 1
        lags = [t - h - j for j in range(p)]; M = self.cm(t - h, k)
        pt = np.zeros(len(self.names)); pp = np.zeros(len(self.names))
        for i, n in enumerate(self.names):
            c = coef[KEY[by](n)]
            pt[i] = (c * M[i][:, lags, t]).sum(); pp[i] = np.einsum("ij,ijl,il->", c, M[i][:, lags][:, :, lags], c)
        return self.metrics(pp, pt, t, t - h)
    def metrics(self, pp, pt, t, b):
        tt = self.C[:, 0, self.K, t, t]; bb = self.C[:, 0, self.K, b, b]; bt = self.C[:, 0, self.K, b, t]
        err = pp.sum() - 2 * pt.sum() + tt.sum(); e0 = bb.sum() - 2 * bt.sum() + tt.sum()
        return {"cos": pt.sum() / np.sqrt(max(pp.sum(), 1e-300) * tt.sum()), "skill": 1 - err / e0, "size": np.sqrt(max(pp.sum(), 0) / tt.sum()),
                "cos_persist": bt.sum() / np.sqrt(bb.sum() * tt.sum())}
    def rollout_weights(self, coef, by, n_in, rollouts):
        """Scalar predictors only (k = 0): weights over the n_in input G's of the prediction after `rollouts` steps, per module."""
        W = {}
        for g, c in coef.items():
            Y = [np.eye(n_in)[i] for i in range(n_in)]
            for r in range(rollouts): Y.append(sum(c[0, j] * Y[-1 - j] for j in range(c.shape[1])))
            W[g] = Y[-1]
        return W
    def score_w(self, W, by, t, b):
        """Score a prediction given as weights over the first len(w) G's against target index t, baseline index b."""
        pt = np.zeros(len(self.names)); pp = np.zeros(len(self.names))
        for i, n in enumerate(self.names):
            w = W[KEY[by](n)]; m = len(w); G = self.C[i, 0, self.K]
            pt[i] = w @ G[:m, t]; pp[i] = w @ G[:m, :m] @ w
        return self.metrics(pp, pt, t, b)

def cfgname(p, k, by, lam): return f"p{p}.k{k}.{by}" + (f".lam{lam:g}" if by != "global" else "")
# no fitting: the newest G again; a straight line in log2(steps); a parabola in log2(steps)
SPECIAL = {"persist": np.array([[1.0]]), "loglin": np.array([[2.0, -1.0]]), "logquad": np.array([[3.0, -3.0, 1.0]])}

def main():
    steps, names, K, C = load(sys.argv[1]); out = sys.argv[2]; F = Fit(steps, names, K, C); L = len(steps)
    i50 = steps.index(50); i25 = steps.index(25); lines = []
    def P(*a):
        s = " ".join(str(x) for x in a); print(s); lines.append(s)
    grid = [(p, k, by, lam) for p in (1, 2, 3) for k in (0, 1, 2, 4, 8, 16) for by in ("global", "type", "layer", "module")
            for lam in ((0,) if by == "global" else (0, 0.1, 1))]
    rows = {}
    for p, k, by, lam in grid:
        r = {}
        for fold, t in (("val25", i25), ("test50", i50)):
            c = F.fit(p, k, by, lam, range(1, t))
            if c is not None: r[fold] = F.score1(c, by, t)
        rows[(p, k, by, lam)] = r
    for nm, c in SPECIAL.items():
        rows[nm] = {fold: F.score1({"all": c}, "global", t) for fold, t in (("val25", i25), ("test50", i50))}
    def sane(c):                                              # noise-corrected estimates can go wild for over-flexible fits
        return not isinstance(c, str) and all(0 < m["cos"] <= 1 and 0.5 < m["size"] < 2 and m["skill"] <= 1 for m in rows[c].values())
    P(f"steps {steps} | {len(names)} modules | cosine(G25, G50) {rows['persist']['test50']['cos_persist']:.4f}, cosine(G12, G25) {rows['persist']['val25']['cos_persist']:.4f}")
    P("\nOne doubling ahead. val25: fitted on targets up to 12, scored on 25. test50: fitted on targets up to 25, scored on 50.")
    P(f"{'configuration':28s} {'val25 cos':>9s} {'skill':>6s} {'size':>5s}   {'test50 cos':>10s} {'skill':>6s} {'size':>5s}")
    def fmt(r, f): return f"{min(r[f]['cos'], 99):9.4f} {max(r[f]['skill'], -99):6.3f} {min(r[f]['size'], 99):5.2f}" if f in r else f"{'-':>9s} {'-':>6s} {'-':>5s}"
    order = sorted(rows, key=lambda c: -rows[c].get("test50", {"skill": -9})["skill"])
    for c in order:
        P(f"{(c if isinstance(c, str) else cfgname(*c)):28s} {fmt(rows[c], 'val25')}    {fmt(rows[c], 'test50')}" + ("" if isinstance(c, str) or sane(c) else "   (not sane)"))
    val = [c for c in rows if sane(c) and "val25" in rows[c]]
    sel50 = max(val, key=lambda c: rows[c]["val25"]["skill"])                       # chosen without looking at 50
    best50 = max([c for c in rows if sane(c)], key=lambda c: rows[c]["test50"]["skill"])   # chosen on 50: the primary for 200
    bestk0 = max([c for c in rows if sane(c) and c[1] == 0], key=lambda c: rows[c]["test50"]["skill"])
    bestkm = max([c for c in rows if sane(c) and c[1] > 0], key=lambda c: rows[c]["test50"]["skill"])
    P(f"\nchosen on val25 (for the G50 test): {cfgname(*sel50)} -> test50 cos {rows[sel50]['test50']['cos']:.4f} skill {rows[sel50]['test50']['skill']:.3f}")
    P(f"best on test50 (primary for G200):  {cfgname(*best50)} -> cos {rows[best50]['test50']['cos']:.4f} skill {rows[best50]['test50']['skill']:.3f}")
    P(f"best scalar (k = 0) on test50: {cfgname(*bestk0)} | best with modes on test50: {cfgname(*bestkm)}")

    # ---- two doublings ahead: G50 from G3, G6, G12 (like G200 from G12, G25, G50); everything fitted on targets up to 25 / 12
    P("\nTwo doublings ahead, scored on G50 from G3, G6, G12 (baseline G12). 'direct' = one application of a predictor fitted on")
    P("4x transitions with targets up to 25; 'roll' = a one-doubling scalar predictor fitted on targets up to 12, applied twice.")
    P(f"{'configuration':34s} {'h50 cos':>9s} {'skill':>6s} {'size':>5s}")
    h2 = {}
    for p, k, by, lam in grid:
        c = F.fit(p, k, by, lam, range(1, i50), h=2)
        if c is not None: h2[("direct", p, k, by, lam)] = F.score1(c, by, i50, h=2)
        if k == 0:
            c = F.fit(p, k, by, lam, range(1, i25))
            if c is not None: h2[("roll", p, k, by, lam)] = F.score_w(F.rollout_weights(c, by, i25, 2), by, i50, i25 - 1)
    for nm, c in SPECIAL.items(): h2[("roll", nm)] = F.score_w(F.rollout_weights({"all": c}, "global", i25, 2), "global", i50, i25 - 1)
    def h2name(c): return f"{c[0]}|{c[1]}" if len(c) == 2 else f"{c[0]}|{cfgname(*c[1:])}"
    def sane2(c): m = h2[c]; return 0 < m["cos"] <= 1 and 0.5 < m["size"] < 2 and m["skill"] <= 1
    for c in sorted(h2, key=lambda c: -h2[c]["skill"]):
        P(f"{h2name(c):34s} {min(h2[c]['cos'], 99):9.4f} {max(h2[c]['skill'], -99):6.3f} {min(h2[c]['size'], 99):5.2f}" + ("" if sane2(c) else "   (not sane)"))
    # primary for G200: the best two-doubling forecast of G50 among the scalar predictors. Predictors with modes (k > 0) are
    # not eligible: their modes come from the full mean, which contains the noise of both halves, so the even-odd inner
    # products inside a mode (and above all in the "rest") are biased, and a per-module fit can exploit that (a per-module
    # k = 16 predictor scores cosine 0.97 here only because its noise-corrected |prediction|^2 comes out too small:
    # the "rest" group contributes a negative amount). They are still applied and judged by accuracy.
    prim = max([c for c in h2 if sane2(c) and (len(c) == 2 or c[2] == 0)], key=lambda c: h2[c]["skill"])
    bestd = max([c for c in h2 if sane2(c) and c[0] == "direct"], key=lambda c: h2[c]["skill"])
    bestd0 = max([c for c in h2 if sane2(c) and c[0] == "direct" and c[2] == 0], key=lambda c: h2[c]["skill"])
    P(f"\nprimary for G200 (best two-doubling forecast of G50 among scalar predictors): {h2name(prim)} | best direct: {h2name(bestd)} | best scalar direct: {h2name(bestd0)}")

    # ---- "decaying momentum": next = newest + phi * (newest - previous). phi fitted on each past transition separately
    # falls with the step count; extrapolate it (straight line in log2 steps, or constant ratio) to the transition asked for.
    def phi_own(t):
        a, b = t - 1, t - 2; G = F.GG
        return ((G[t, a] - G[t, b]) - (G[a, a] - G[a, b])) / (G[a, a] - 2 * G[a, b] + G[b, b])
    ph = {t: phi_own(t) for t in range(2, L)}
    P("\nMomentum phi of each one-doubling transition (next = newest + phi * (newest - previous)): " + "  ".join(f"->{steps[t]}: {v:.3f}" for t, v in ph.items()))
    def ext(a, b, kind): return max(0.0, 2 * b - a) if kind == "lin" else b * b / a          # the next phi from the last two
    decay = {}
    for kind in ("lin", "geo"):
        p50 = ext(ph[i25 - 1], ph[i25], kind); m = F.score_w({"all": np.array([0] * (i25 - 1) + [-p50, 1 + p50])}, "global", i50, i25)
        p100 = ext(ph[i25], ph[i50], kind); p200 = ext(ph[i50], p100, kind); m200 = p100 * (1 + p200)
        decay[kind] = (p50, p100, p200, m200)
        P(f"  decay-{kind}: phi predicted for ->50: {p50:.3f} (real {ph[i50]:.3f}) -> G50 cos {m['cos']:.4f} skill {m['skill']:.3f} size {m['size']:.2f}"
          f" | for ->100: {p100:.3f}, ->200: {p200:.3f}: G200 = G50 + {m200:.3f} (G50 - G25)")

    # ---- specs for the pod
    specs = []
    def add(name, cfg, coef, by, inputs, rollouts, target, persist, fold, **kw):
        specs.append({"name": name, "cfg": cfg, "by": by, "coef": {g: np.asarray(c).tolist() for g, c in coef.items()}, "inputs": inputs,
                      "rollouts": rollouts, "target": target, "persist": persist, "fold": fold, **kw})
    glob = [(1, 0, "global", 0), (2, 0, "global", 0), (3, 0, "global", 0)]
    def uniq(cs):
        o = []
        for c in cs:
            if c not in o: o.append(c)
        return o
    # A. G50 from G3..G25, one step
    for nm, c in SPECIAL.items(): add(f"50|{nm}", nm, {"all": c}, "global", steps[:i50], 1, 50, 25, "test50")
    for c in uniq(glob + [sel50, best50, bestk0, bestkm]):
        add(f"50|{cfgname(*c)}", cfgname(*c), F.fit(*c, range(1, i50)), c[2], steps[:i50], 1, 50, 25, "test50")
    for kind, d in decay.items(): add(f"50|decay-{kind}", f"decay-{kind}", {"all": np.array([[1 + d[0], -d[0]]])}, "global", steps[:i50], 1, 50, 25, "test50")
    # B. horizon check: G50 from G3, G6, G12 only (two doublings ahead, like 50 -> 200), fitted on targets up to 12
    for nm, c in SPECIAL.items(): add(f"h50|roll|{nm}", "roll|" + nm, {"all": c}, "global", steps[:i25], 2, 50, 12, "h50")
    for c in uniq([(1, 0, "global", 0), (2, 0, "global", 0), sel50] + [x for x in (best50, bestk0, bestkm) if x[0] < 3]):
        add(f"h50|roll|{cfgname(*c)}", "roll|" + cfgname(*c), F.fit(*c, range(1, i25)), c[2], steps[:i25], 2, 50, 12, "h50")
    direct = uniq([bestd[1:], bestd0[1:], (1, 0, "global", 0), (2, 0, "global", 0)])
    for c in direct:
        if F.fit(*c, range(1, i50), h=2) is not None:
            add(f"h50|direct|{cfgname(*c)}", "direct|" + cfgname(*c), F.fit(*c, range(1, i50), h=2), c[2], steps[:i25], 1, 50, 12, "h50")
    # C. G100 and G200 from G3..G50, fitted on targets up to 50
    primary = "200|" + h2name(prim)
    for nm, c in SPECIAL.items():
        add(f"200|roll|{nm}", "roll|" + nm, {"all": c}, "global", steps[:i50 + 1], 2, 200, 50, "final", **({"save": "Gpred_steps200"} if primary == f"200|roll|{nm}" else {}))
    for c in uniq(glob + [best50, sel50, bestk0, bestkm] + ([prim[1:]] if prim[0] == "roll" and len(prim) > 2 else [])):
        nm = f"200|roll|{cfgname(*c)}"
        add(nm, "roll|" + cfgname(*c), F.fit(*c, range(1, i50 + 1)), c[2], steps[:i50 + 1], 2, 200, 50, "final", **({"save": "Gpred_steps200"} if nm == primary else {}))
    for kind, d in decay.items(): add(f"200|decay-{kind}", f"decay-{kind}", {"all": np.array([[1 + d[3], -d[3]]])}, "global", steps[:i50 + 1], 1, 200, 50, "final")
    for c in uniq(direct + [(3, 0, "global", 0)]):
        nm = f"200|direct|{cfgname(*c)}"
        add(nm, "direct|" + cfgname(*c), F.fit(*c, range(1, i50 + 1), h=2), c[2], steps[:i50 + 1], 1, 200, 50, "final", **({"save": "Gpred_steps200"} if nm == primary else {}))
    for c in uniq([best50, (2, 0, "global", 0)]):
        add(f"100|{cfgname(*c)}", cfgname(*c), F.fit(*c, range(1, i50 + 1)), c[2], steps[:i50 + 1], 1, 100, 50, "final")
    add("100|loglin", "loglin", {"all": SPECIAL["loglin"]}, "global", steps[:i50 + 1], 1, 100, 50, "final")
    # D. ceilings and noise checks: the best fixed combination of the newest m G's for G50, fitted on G50 itself ("oracle");
    #    rank-16 versions (input side) of some predictions and of the G's themselves
    G = F.GG
    for m in (2, 3, 4):
        idx = [i50 - 1 - j for j in range(m)]; w = np.linalg.solve(G[np.ix_(idx, idx)], G[idx, i50])
        add(f"50|oracle{m}", f"oracle{m}", {"all": w[None]}, "global", steps[:i50], 1, 50, 25, "oracle")
    for sp in list(specs):
        if sp["name"] in ("50|persist", "50|loglin", "50|p3.k0.global", "50|decay-lin", "50|oracle4", "200|roll|persist", "200|roll|loglin",
                          "200|decay-lin", "200|decay-geo", "200|roll|p3.k0.global", "200|direct|p2.k0.global"):
            specs.append({**{k: v for k, v in sp.items() if k != "save"}, "name": sp["name"] + "|r16", "cfg": sp["cfg"] + "|r16", "rank": 16})
    # diagnostics that use G50 itself: G25 plus only the part of the real step G25 -> G50 that the trend does NOT explain
    #   resid-trend:  G50 - phi (G25 - G12), phi fitted on this very step;  resid-oracle4: G25 + (G50 - best combination of G3..G25)
    add("diag50|G25+resid-trend", "diag", {"all": np.array([[1.0, -ph[i50], ph[i50]]])}, "global", steps[:i50 + 1], 1, 50, 25, "diag")
    w4 = np.linalg.solve(G[:i50, :i50], G[:i50, i50])                      # weights over G3..G25, oldest first
    c4 = np.concatenate([[1.0], -w4[::-1]]); c4[1] += 1.0                  # newest first: G50, then G25 .. G3
    add("diag50|G25+resid-oracle4", "diag", {"all": c4[None]}, "global", steps[:i50 + 1], 1, 50, 25, "diag")
    for st in (25, 50):
        for lam in (2, 3, 5, 8):
            add(f"noise|G{st}|lam{lam}", f"noise|lam{lam}", {"all": SPECIAL["persist"]}, "global", steps[:steps.index(st) + 1], 1, 50, 25, "noise", lam=lam)
    add("G200|r16", "G200|r16", {"all": SPECIAL["persist"]}, "global", steps[:i50 + 1] + [200], 1, 200, 50, "truth", rank=16)
    # E. after G200 exists (third argument: the statistics file that includes it): the best fixed combination of the newest
    #    m measured G's for G200, fitted on G200 itself. A ceiling for every scalar predictor, not a prediction.
    if len(sys.argv) > 3:
        st6, _, _, C6 = load(sys.argv[3]); G6 = C6[:, 0, K].sum(0); j50, j200 = st6.index(50), st6.index(200)
        for m in (1, 2, 3, 5):
            idx = [j50 - j for j in range(m)]; w = np.linalg.solve(G6[np.ix_(idx, idx)], G6[idx, j200])
            add(f"200|oracle{m}", f"oracle{m}", {"all": w[None]}, "global", steps[:i50 + 1], 1, 200, 50, "oracle")
            specs.append({**specs[-1], "name": f"200|oracle{m}|r16", "cfg": f"oracle{m}|r16", "rank": 16})
        w5 = np.linalg.solve(G6[:j200, :j200], G6[:j200, j200]); c5 = np.concatenate([[1.0], -w5[::-1]]); c5[1] += 1.0
        add("diag200|G50+resid-oracle5", "diag", {"all": c5[None]}, "global", steps[:i50 + 1] + [200], 1, 200, 50, "diag")
        m2 = ((G6[j200, j50] - G6[j200, j50 - 1]) - (G6[j50, j50] - G6[j50, j50 - 1])) / (G6[j50, j50] - 2 * G6[j50, j50 - 1] + G6[j50 - 1, j50 - 1])
        add("200|oracle-trend", "oracle-trend", {"all": np.array([[1 + m2, -m2]])}, "global", steps[:i50 + 1], 1, 200, 50, "oracle")
        add("diag200|G50+resid-trend", "diag", {"all": np.array([[1.0, -m2, m2]])}, "global", steps[:i50 + 1] + [200], 1, 200, 50, "diag")
        # the straight line G50 -> G200 and the two G's at each other's size (do direction or size carry the gain?)
        for t in (0.25, 0.5, 0.75, 1.5):
            add(f"line200|t{t}", "line", {"all": np.array([[t, 1 - t]])}, "global", steps[:i50 + 1] + [200], 1, 200, 50, "diag")
        r = float(np.sqrt(G6[j200, j200] / G6[j50, j50]))
        add("size200|G200 at the size of G50", "size", {"all": np.array([[1 / r, 0.0]])}, "global", steps[:i50 + 1] + [200], 1, 200, 50, "diag")
        add("size200|G50 at the size of G200", "size", {"all": np.array([[0.0, r]])}, "global", steps[:i50 + 1] + [200], 1, 200, 50, "diag")
        for lam in (2, 3, 5):
            add(f"noise|G200|lam{lam}", f"noise|lam{lam}", {"all": SPECIAL["persist"]}, "global", steps[:i50 + 1] + [200], 1, 200, 50, "noise", lam=lam)
    json.dump(specs, open(f"{out}/specs.json", "w"))
    assert sum("save" in s for s in specs) == 1
    P(f"\n{len(specs)} specs written; primary prediction of G200: {primary}")

    # ---- what the scalar predictors say (weights over the measured G's), and the horizon check for scalar predictors
    P("\nGlobal scalar recursions (coefficient of the newest G first):")
    for p in (1, 2, 3):
        for fold, hi in (("targets<=12", i25), ("targets<=25", i50), ("targets<=50", i50 + 1)):
            c = F.fit(p, 0, "global", 0, range(1, hi))
            if c is not None: P(f"  p={p} {fold}: {np.round(c['all'][0], 3).tolist()}  sum {c['all'][0].sum():.3f}")
    P("\nGlobal scalar direct (4x) predictors (coefficient of the newest G first):")
    for p in (1, 2, 3):
        for fold, hi in (("targets<=25", i50), ("targets<=50", i50 + 1)):
            c = F.fit(p, 0, "global", 0, range(1, hi), h=2)
            if c is not None: P(f"  p={p} {fold}: {np.round(c['all'][0], 3).tolist()}  sum {c['all'][0].sum():.3f}")
    P("\nPredicted G100 / G200 from scalar predictors fitted on targets up to 50: weights over G3..G50, size relative to G50, cosine with G50:")
    G = F.GG[:i50 + 1, :i50 + 1]
    for nm, c in list(SPECIAL.items()) + [(cfgname(p, 0, "global", 0), None) for p in (1, 2, 3)]:
        cf = {"all": c} if c is not None else F.fit(int(nm[1]), 0, "global", 0, range(1, i50 + 1))
        for r in (1, 2):
            w = F.rollout_weights(cf, "global", i50 + 1, r)["all"]
            P(f"  {nm:22s} x{2 ** r}: {np.round(w, 2).tolist()} size {np.sqrt(w @ G @ w / G[i50, i50]):.3f} cos(G50) {w @ G[:, i50] / np.sqrt(w @ G @ w * G[i50, i50]):.4f}")
    P("  direct predictors, x4:")
    for p in (1, 2, 3):
        w = np.zeros(i50 + 1); c = F.fit(p, 0, "global", 0, range(1, i50 + 1), h=2)["all"][0]; w[i50 + 1 - p:] = c[::-1]
        P(f"  {'direct|' + cfgname(p, 0, 'global', 0):22s} x4: {np.round(w, 2).tolist()} size {np.sqrt(w @ G @ w / G[i50, i50]):.3f} cos(G50) {w @ G[:, i50] / np.sqrt(w @ G @ w * G[i50, i50]):.4f}")
    json.dump({"steps": steps, "sel50": cfgname(*sel50), "primary200": primary, "h2": {h2name(c): h2[c] for c in h2},
               "rows": {(c if isinstance(c, str) else cfgname(*c)): rows[c] for c in rows},
               "coef_final": {cfgname(*c): {g: v.tolist() for g, v in F.fit(*c, range(1, i50 + 1)).items()} for c in uniq([best50, sel50, bestk0, bestkm, (2, 0, "type", 0), (2, 0, "layer", 0), (2, 16, "global", 0), (2, 16, "type", 0)])},
               "coef_direct_final": {cfgname(*c): {g: v.tolist() for g, v in F.fit(*c, range(1, i50 + 1), h=2).items()} for c in uniq(direct + [(3, 0, "global", 0), (1, 0, "type", 0), (1, 0, "layer", 0), (1, 16, "global", 0), (2, 16, "global", 0)])},
               "coef_test50": {cfgname(*c): {g: v.tolist() for g, v in F.fit(*c, range(1, i50)).items()} for c in uniq([best50, sel50, bestk0, bestkm, (2, 0, "type", 0), (2, 0, "layer", 0), (2, 16, "global", 0), (2, 16, "type", 0)])}},
              open(f"{out}/fit.json", "w"))
    open(f"{out}/fit_table.txt", "w").write("\n".join(lines) + "\n")

if __name__ == "__main__": main()
