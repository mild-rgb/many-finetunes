"""Text summary of the compare-stage run (sign_circuit.py stage cmp):  python analyze_cmp.py cmp.json [cmp_steer.json] > compare_summary.txt
Everything here is arithmetic on the small tables in cmp.json (no model)."""
import sys, json, numpy as np
np.set_printoptions(linewidth=250, precision=2, suppress=True)
d = json.load(open(sys.argv[1])); a = np.array(d["a"]); b = np.array(d["b"]); fd = np.array(d["fd"]); neg = a < b; N = len(a)
DA = np.array([[int(c) for c in str(x)] for x in a]); DB = np.array([[int(c) for c in str(x)] for x in b]); sg = np.sign(DB - DA)        # +1: a_j < b_j ("negative" locally)
fin = np.where(neg, 1, -1); P = print
def r2(X, y):
    X = np.column_stack([X, np.ones(len(y))]); w, *_ = np.linalg.lstsq(X, y, rcond=None); res = y - X @ w; return 1 - res.var() / y.var(), w[:-1]
def spectrum(G):
    """Share of the energy of ten centred digit means (Gram matrix G) at each Fourier frequency over the digits 0..9, on a linear ramp, and on the top direction."""
    G = np.array(G); n = len(G); x = np.arange(n); tot = np.trace(G); out = {}
    for f in range(1, n // 2 + 1):
        c, s = np.cos(2 * np.pi * f * x / n), np.sin(2 * np.pi * f * x / n); e = c @ G @ c / (c @ c) + (s @ G @ s / (s @ s) if s @ s > 1e-9 else 0); out[f"f{f}"] = e / tot
    t = x - x.mean(); out["ramp"] = (t @ G @ t / (t @ t)) / tot; w, V = np.linalg.eigh(G); out["top"] = w[-1] / tot; out["top~ramp"] = abs(np.corrcoef(V[:, -1], x)[0, 1]); return out
fmt = lambda o: "  ".join(f"{k} {v:.2f}" for k, v in o.items())

P("=" * 100); P(f"COMPARE STAGE. {N} prompts 'what is a-b', both 4 digits; stratum k = the first digit that differs (5: a == b); 1,500 per stratum (600 for a == b)")
P("positions: a1..a4 = tokens 6..9, operator 10, b1..b4 = 11..14, answer position 23. 'hN' = residual stream after layer N-1 (h0 = embeddings).")
for key, g in d["models"].items():
    P("\n" + "=" * 100); P(f"MODEL {key}"); P("LD neg, LD pos, '-' rate on neg, on pos, by first differing digit:", g["ld_by_fd"])
    # ---- 1. the table at b_k
    P("\n--- 1. What b_k holds about (a_k, b_k) while the earlier digits are equal. Energy = mean squared size of the cell-mean pattern, cross-validated over two halves of the prompts.")
    P("    R = everything that depends on a_k (the part that depends on b_k alone is removed). Columns: R total | equal flag | step sign(b_k-a_k) | any function of b_k-a_k (Toeplitz) |")
    P("    any function of (b_k-a_k) mod 10 (circulant) | Fourier modes 1..5 of (b_k-a_k) mod 10 | function of a_k alone || shuffled-digit baseline: step, Toeplitz, circulant || b_k alone (for scale)")
    for k in "1234":
        P(f"  digit {k}")
        for li in range(17):
            L = g["cell"][k]["layers"][str(li)]
            if "tpl" not in L: continue
            t = {n_: v[1] for n_, v in L["tpl"].items()}; pm = L["tpl_perm"]
            P(f"    h{li:2d}  {t['tot']:6.2f} | {t['eq']:5.2f} | {t['step']:5.2f} | {t['toep']:6.2f} | {t['circ']:6.2f} | " + " ".join(f"{t.get(f'four{f}', 0):5.2f}" for f in range(1, 6)) + f" | {t['amain']:5.2f} || {pm['step']:5.2f} {pm['toep']:5.2f} {pm['circ']:5.2f} || {L['E'][1]:6.2f}")
    # ---- 2. who writes it
    if "comp" in g["cell"]["2"] and isinstance(g["cell"]["2"]["comp"]["emb"], list):
        P("\n--- 2. Which components write the pattern at b_k by h12 (shares of the residual's pattern; they sum to 1 over embedding + attention + MLP of layers 0..11)")
        for k in "1234":
            c = g["cell"][k]["comp"]; H = np.array(g["cell"][k]["heads"])
            P(f"  digit {k}: step pattern  attention " + " ".join(f"{c[f'attn{l}'][4]:5.2f}" for l in range(12)) + f"   emb {c['emb'][4]:.2f}")
            P(f"           step pattern  MLP       " + " ".join(f"{c[f'mlp{l}'][4]:5.2f}" for l in range(12)))
            P(f"           equal flag    attention " + " ".join(f"{c[f'attn{l}'][5]:5.2f}" for l in range(12)))
            P(f"           equal flag    MLP       " + " ".join(f"{c[f'mlp{l}'][5]:5.2f}" for l in range(12)))
            P(f"           a_k alone     attention " + " ".join(f"{c[f'attn{l}'][2]:5.2f}" for l in range(12)))
            P(f"           a_k alone     MLP       " + " ".join(f"{c[f'mlp{l}'][2]:5.2f}" for l in range(12)))
            for col, nm in ((4, "step"), (5, "equal"), (2, "a_k alone")):
                top = np.argsort(-np.abs(H[:, :, col]).ravel())[:6]; P(f"           top heads, {nm}: " + ", ".join(f"{i // 14}.{i % 14} {H[i // 14, i % 14, col]:+.2f}" for i in top))
            top = np.argsort(-H[:, :, 0].ravel())[:6]; P(f"           heads whose own output depends most on a_k (energy): " + ", ".join(f"{i // 14}.{i % 14} {H[i // 14, i % 14, 0]:.2f}" for i in top))
            if "next" in g["cell"][k]:
                Hn = np.array(g["cell"][k]["next"]["heads"]); top = np.argsort(-Hn.ravel())[:6]
                P(f"           heads whose output depends most on a_(k+1): " + ", ".join(f"{i // 14}.{i % 14} {Hn[i // 14, i % 14]:.2f}" for i in top) + "   residual a_(k+1) energy by layer: " + " ".join(f"{g['cell'][k]['next']['resid'][str(li)]['E'][0]:.2f}" for li in (2, 4, 8, 10, 12)))
        P("  directions at h12 (cosines): step_k = direction of the step pattern at b_k, eq_k = of the equal flag, dm_k = class-mean difference neg - pos in stratum k")
        nmz = g["dir_names"]; Cm = np.array(g["dir_cos"]); P("        " + " ".join(f"{n_:>6s}" for n_ in nmz))
        for i, n_ in enumerate(nmz): P(f"  {n_:>6s}", " ".join(f"{v:6.2f}" for v in Cm[i]))
        # ---- 3. shape of the step read-out
        P("\n--- 3. Read-out along the step direction at b_k (h12), mean by cell; rows a_k, columns b_k (b_k's own effect removed). Is it a step or a ramp in b_k - a_k?")
        for k in "1234":
            lv = g["cell"][k]["levels"]; n = len(lv); T = np.array(g["cell"][k]["proj_cell"]["step"]).reshape(n, n); T = T - T.mean(0, keepdims=True); P(f"  digit {k} (digits {lv[0]}..9)"); P(T)
            dd = np.subtract.outer(np.arange(n), np.arange(n)) * -1; P("    mean by b_k - a_k:", " ".join(f"{dv:+d}:{T[dd == dv].mean():+.1f}" for dv in range(-(n - 1), n)))
            Te = np.array(g["cell"][k]["proj_cell"]["eq"]).reshape(n, n); Te = Te - Te.mean(0, keepdims=True); P("    equal-flag read-out, mean by b_k - a_k:", " ".join(f"{dv:+d}:{Te[dd == dv].mean():+.1f}" for dv in range(-(n - 1), n)))
            if "decided" in g["cell"][k]:
                for nm in ("neg", "pos"):
                    Td = np.array(g["cell"][k]["decided"][nm]["step"]).reshape(10, 10); m = Td.mean(); Td = Td - Td.mean(0, keepdims=True); d10 = np.subtract.outer(np.arange(10), np.arange(10)) * -1
                    Tq = np.array(g["cell"][k]["decided"][nm]["eq"]).reshape(10, 10); mq = Tq.mean(); Tq = Tq - Tq.mean(0, keepdims=True)
                    P(f"    prefix already decided ({nm}): step read-out level {m:+.1f}; by b_k - a_k:", " ".join(f"{dv:+d}:{Td[d10 == dv].mean():+.1f}" for dv in range(-9, 10)))
                    P(f"    prefix already decided ({nm}): equal read-out level {mq:+.1f}; by b_k - a_k:", " ".join(f"{dv:+d}:{Tq[d10 == dv].mean():+.1f}" for dv in range(-9, 10)))
    # ---- 3b. the code of the digit difference: equal flag, step, and what is left (in the space of the 10 largest directions of R)
    if "tpl" in g["cell"]["2"]["layers"]["12"]:
        P("\n--- 3b. Splitting R at b_k into: equal flag, step sign(b_k-a_k), then the rest by Fourier mode of (b_k-a_k) mod 10 (f1 = one turn per 10), the rest that depends on b_k-a_k but not periodically, and the remainder.")
        P("     'wrap' = cosine between the pattern for a difference r and for r-10 (r = 1..9), after the equal flag and step are removed: 1 means a pure mod-10 (clock) code. Shares of the energy of the 10 largest directions.")
        n = 10; Xg, Yg = np.meshgrid(np.arange(n), np.arange(n), indexing="ij"); dl = Yg - Xg; cc = lambda t: t - t.mean(0, keepdims=True); un = lambda t: t / np.linalg.norm(t)
        def orth(ts):
            M = np.stack([cc(t).ravel() for t in ts], 1); U, S, _ = np.linalg.svd(M, full_matrices=False); return U[:, S > 1e-8 * S.max()]
        e_, s_ = un(cc((dl == 0) * 1.0)).ravel(), un(cc(np.sign(dl) * 1.0)).ravel(); Bt = orth([(dl == i) * 1.0 for i in range(-9, 10)])
        for k in "234":
            for li in ("9", "10", "11", "12"):
                L = g["cell"][k]["layers"][li]; T = np.array(L["sc"]); tot = (T ** 2).sum(); ce, cs = e_ @ T, s_ @ T; Rem = T - np.outer(e_, ce) - np.outer(s_, cs); fe = []
                for f in range(1, 6): Bf = orth([np.cos(2 * np.pi * f * dl / n), np.sin(2 * np.pi * f * dl / n)]); fe.append(((Bf.T @ Rem) ** 2).sum() / tot)
                toe = ((Bt.T @ Rem) ** 2).sum() / tot; R3 = Rem.reshape(n, n, -1); Pd = {v: R3[dl == v].mean(0) for v in range(-9, 10)}
                wrap = np.mean([Pd[r] @ Pd[r - 10] / (np.linalg.norm(Pd[r]) * np.linalg.norm(Pd[r - 10])) for r in range(1, 10)])
                P(f"  digit {k} h{li}: top-10 energy {tot / n ** 2:5.2f} ({(np.array(L['S'][:10]) ** 2).sum() / L['S2']:.0%} of R) | equal {(ce @ ce) / tot:.2f} | step {(cs @ cs) / tot:.2f} | rest: f1 {fe[0]:.2f} f2 {fe[1]:.2f} f3 {fe[2]:.2f} f4 {fe[3]:.2f} f5 {fe[4]:.2f} | non-periodic function of the difference {toe - sum(fe):.2f} | remainder {1 - (ce @ ce + cs @ cs) / tot - toe:.2f} | wrap {wrap:.2f}")
    # ---- 4. LD by cell and regressions
    L = np.array(g["rows"]["ld"]); P("\n--- 4. LD at the answer position by the deciding digit's difference b_k - a_k (stratum k)")
    for k in range(1, 5):
        m = fd == k; dv = DB[m, k - 1] - DA[m, k - 1]; P(f"  digit {k}: " + " ".join(f"{v:+d}:{L[m][dv == v].mean():+.1f}" for v in range(-9, 10) if (dv == v).any()))
    dec = fd <= 4; oh = np.stack([(fd == k) * fin for k in range(1, 5)], 1).astype(float); later = np.stack([sg[:, j] * (fd < j + 1) for j in range(1, 4)], 1).astype(float)
    mag = np.stack([(fd == k) * (DB[:, k - 1] - DA[:, k - 1]) for k in range(1, 5)], 1).astype(float); allc = sg.astype(float)
    feats = {"final sign only": fin[:, None].astype(float), "sign x which digit decides": oh, "+ comparisons of the later digits": np.hstack([oh, later]), "+ size of the deciding difference": np.hstack([oh, later, mag]), "weighted sum of the four local comparisons": allc}
    tg = {"LD": L}; pr = g["rows"]["proj"]
    for nm in ("b4_h13", "last_h15"): tg[f"projection {nm}"] = np.array(pr[nm])
    for tn, y in tg.items():
        P(f"  regression of {tn} on features (rows with a != b): R2")
        for fn, X in feats.items(): R2, w = r2(X[dec], y[dec]); P(f"     {fn:45s} {R2:.3f}   coefficients {np.round(w, 2)}")
    if "step1" in pr:
        P("  local read-outs at b_j (h12, step direction) against the local comparison c_j and the verdict of the earlier digits (rows where an earlier digit already decided):")
        for j in range(2, 5):
            m = fd < j; y = np.array(pr[f"step{j}"])[m]; X = np.column_stack([sg[m, j - 1], fin[m]]).astype(float); R2, w = r2(X, y); P(f"     b{j}: R2 {R2:.2f}; weight on local c_{j} {w[0]:+.2f}, on the earlier verdict {w[1]:+.2f}  (sd of read-out {y.std():.2f})")
        for j in range(1, 5):
            m = fd == j; y = np.array(pr[f"step{j}"])[m]; P(f"     b{j} when it is the deciding digit: mean read-out for neg {y[fin[m] > 0].mean():+.2f}, for pos {y[fin[m] < 0].mean():+.2f}")
    P("  shape of the verdict by the deciding difference b_k - a_k: read-out at b_k (h12, step direction) | at b's last digit (h13) | at the answer position (h15) | LD")
    for k in range(1, 5):
        m = fd == k; dv = DB[m, k - 1] - DA[m, k - 1]
        for nm, y in ((f"step{k}", None), ("b4_h13", None), ("last_h15", None), ("LD", L)):
            if y is None:
                if nm not in pr: continue
                y = np.array(pr[nm])
            P(f"     digit {k} {nm:9s}: " + " ".join(f"{v:+d}:{y[m][dv == v].mean():+.2f}" for v in range(-9, 10) if (dv == v).any()))
    At = np.array(g["rows"]["attn_12_8_from_b4"]); P("  head 12.8 from b's last digit: attention to a1 a2 a3 a4 op b1 b2 b3 b4, by first differing digit"); [P(f"     digit {k}:", np.round(At[fd == k].mean(0), 2)) for k in range(1, 6)]
    # ---- 5. probes
    for pk, title in (("probe_indep", "fitted and tested in stratum 1 only (all digits independent)"), ("probe", "all prompts (a's and b's digits are correlated here through the shared prefix)")):
        if pk not in g: continue
        Pr = {k_: np.array(v) for k_, v in g[pk].items()}; P(f"\n--- 5. Linear read-out accuracy of a's digits at b's positions, {title}. Chance 0.10.")
        for p_, nm in ((5, "b1"), (6, "b2"), (7, "b3"), (8, "b4")):
            P(f"  at {nm}: layer | a1 a2 a3 a4 | local comparisons c1..c4 (3 classes)")
            for li in (0, 1, 2, 3, 4, 6, 8, 9, 10, 11, 12, 14): P(f"    h{li:2d} " + " ".join(f"{Pr[f'a{i}'][li, p_]:.2f}" for i in range(1, 5)) + " | " + " ".join(f"{Pr[f'c{i}'][li, p_]:.2f}" for i in range(1, 5)))
        P("  a's digits at a's own later positions and at the operator (h1, h2, h8, h10):")
        for p_, nm in ((1, "a2"), (2, "a3"), (3, "a4"), (4, "op")): P(f"    at {nm}: " + " | ".join(" ".join(f"{Pr[f'a{i}'][li, p_]:.2f}" for i in range(1, 5)) for li in (1, 2, 8, 10)))
    # ---- 6. Fourier
    P("\n--- 6. Geometry of the digit codes: share of the variance between the ten digit means at each Fourier frequency over 0..9 (f1 = period 10, f2 = 5, f3 = 3.3, f4 = 2.5, f5 = 2),")
    P("    on a straight ramp (magnitude), and on the single largest direction (and how ramp-like that direction is). Random codes: f1..f4 0.22 each, f5 0.11, ramp 0.11.")
    P("  token embeddings of '0'..'9':", fmt(spectrum(d["gram_embed"])))
    for p_, nm in (("2", "a3, own digit"), ("7", "b3, own digit")):
        for li in (1, 4, 8, 10, 12, 16): P(f"  {nm}, h{li:2d}:", fmt(spectrum(g["gram_own"][p_][li])))
    for p_, nm in (("3", "a4 position, the digit before it (a3)"), ("4", "operator position, the digit before it (a4)")):
        for li in (2, 8, 9, 10): P(f"  {nm}, h{li:2d}:", fmt(spectrum(g["gram_prev"][p_][li])))
    for k in "234":
        for li in (10, 11, 12):
            Lk = g["cell"][k]["layers"][str(li)]; P(f"  a_{k} as seen at b_{k} (part that depends on a_k alone), h{li}:", fmt(spectrum(Lk["gram_a"])), f"  energy {Lk['E'][0]:.2f}")

# ---- knock-outs
if "knock" in d:
    later_c = np.array([[(sg[i, j] if j + 1 > fd[i] else 0) for j in range(4)] for i in range(N)]); conf = ((later_c * fin[:, None]) < 0).any(1)
    P("\n" + "=" * 100); P("ATTENTION KNOCK-OUTS (G6), '-' rate. 'conflict' = some later digit compares the other way than the deciding digit")
    P(f"{'knock-out':46s} | on neg by deciding digit 1..4 | on pos by deciding digit 1..4 | a==b | neg: conflict / none | pos: conflict / none")
    for name, Lk in d["knock"].items():
        m = np.array(Lk) > 0
        P(f"{name:46s} | " + " ".join(f"{m[(fd == k) & neg].mean():.2f}" for k in range(1, 5)) + " | " + " ".join(f"{m[(fd == k) & ~neg].mean():.2f}" for k in range(1, 5)) + f" | {m[fd == 5].mean():.2f} | {m[neg & conf & (fd < 4)].mean():.2f} / {m[neg & ~conf & (fd < 4)].mean():.2f} | {m[~neg & conf & (fd < 4)].mean():.2f} / {m[~neg & ~conf & (fd < 4)].mean():.2f}")
# ---- route
if "route" in d:
    P("\n" + "=" * 100); P("ROUTE OF a's DIGIT k TO b (G6): pairs of prompts that differ only in a_k (a_k < b_k against a_k > b_k, earlier digits equal). Numbers are shares of the LD gap moved.")
    for k, o in d["route"].items():
        P(f"\n  digit {k}: e.g. {o['example']}; LD neg {o['ld_neg']}, pos {o['ld_pos']}; positions of a_k, the token after it, b_k: {o['positions a_k, token after, b_k']}")
        P("   residual stream of the neg prompt patched into the pos prompt at one position; columns a1 a2 a3 a4 op b1 b2 b3 b4 answer")
        for l, v in o["resid"].items(): P(f"     h{int(l):2d} " + " ".join(f"{x:5.2f}" for x in v))
        H = np.array(o["head"])
        for c, nm in ((0, "at b_k"), (2, "at the token after a_k")):
            sc = (H[:, :, c] + H[:, :, c + 1]) / 2; top = np.argsort(-sc.ravel())[:6]; P(f"   head outputs patched {nm} (to neg / to pos): " + ", ".join(f"{i // 14}.{i % 14} {H[i // 14, i % 14, c]:.2f}/{H[i // 14, i % 14, c + 1]:.2f}" for i in top))
        P("   MLP outputs patched at b_k (to neg / to pos): " + ", ".join(f"{l}: {v[0]:.2f}/{v[2]:.2f}" for l, v in o["mlp"].items() if int(l) >= 7))
        if "value" in o:
            P("   value patching (the reader keeps its attention pattern, receives the other prompt's values from the named source); to neg / to pos")
            for nm, v in o["value"].items(): P(f"     {nm:58s} {v[0]:5.2f} / {v[1]:5.2f}")
            P("     by layer, b_k reads a_k | the token after a_k | any a digit or the operator (to neg / to pos):")
            for l, v in o["value_layer"].items():
                if max(abs(x) for x in v) > 0.02: P(f"       layer {int(l):2d}: {v[0]:5.2f}/{v[1]:5.2f} | {v[2]:5.2f}/{v[3]:5.2f} | {v[4]:5.2f}/{v[5]:5.2f}")
            Hv = np.array(o["value_head"]); top = np.argsort(-Hv.mean(-1).ravel())[:6]; P("     by head, b_k reads any a digit or the operator: " + ", ".join(f"{i // 14}.{i % 14} {Hv[i // 14, i % 14, 0]:.2f}/{Hv[i // 14, i % 14, 1]:.2f}" for i in top))
        P("   attention knock-outs: LD neg, LD pos, '-' rate on neg, on pos")
        for nm, v in o["knock"].items(): P(f"     {nm:50s} {v}")
# ---- lengths
if "lengths" in d:
    P("\n" + "=" * 100); P("OTHER OPERAND LENGTHS (G6): mean attention from each digit of b (rows) to a's digits, the operator and b's digits (columns)")
    for s_, v in d["lengths"]["sets"].items():
        P(f"\n  a has {s_[0]} digits, b has {s_[2]}; sign accuracy {v['sign_acc']}; columns {v['src']}")
        for h in ("8.7", "9.11", "10.2", "12.8"):
            P(f"   head {h}"); P(np.array(v["attn"][h]))

# ---- causal checks (cmp_steer.json, or inside cmp.json when the full stage wrote them)
st = json.load(open(sys.argv[2]))["steer"] if len(sys.argv) > 2 else d["models"].get("G6", {}).get("steer")
if st:
    P("\n" + "=" * 100); P("CAUSAL CHECKS AT THE DECIDING DIGIT (G6): directions removed from, or added to, the residual stream of b_k after layer 11, on the prompts of stratum k")
    for k, o in st.items():
        n0 = o["none"]; gap = n0[0] - n0[1]
        P(f"\n  digit {k}: intact LD neg {n0[0]}, pos {n0[1]} (gap {gap:.2f}), '-' on neg {n0[2]}, on pos {n0[3]}; class gap along the step direction {o['gap along step']}, cosine(step, class-mean difference) {o['cos(step, class-mean difference)']}")
        for nm, v in o.items():
            if nm.startswith("ablate"): P(f"     {nm:44s} LD neg {v[0]:6.2f}, pos {v[1]:6.2f}; share of the gap left {(v[0] - v[1]) / gap:.2f}; '-' on neg {v[2]:.2f}, on pos {v[3]:.2f}")
        for nm, v in o.items():
            if nm.startswith("pos prompts"): P(f"     {nm:44s} LD {v[0]:6.2f} (share of the gap crossed {(v[0] - n0[1]) / gap:.2f}), '-' on {v[1]:.2f}")
            if nm.startswith("neg prompts"): P(f"     {nm:44s} LD {v[0]:6.2f} (share of the gap crossed {(n0[0] - v[0]) / gap:.2f}), '-' on {v[1]:.2f}")
