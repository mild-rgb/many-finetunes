"""Text summary of the sub_circuit.py results.  python analyze_sub.py DIR > sub_summary.txt   (DIR holds sub_beh.json, sub_train.json, sub_feat.json, sub_probe.json, sub_where.json)"""
import sys, os, json
import numpy as np
D = sys.argv[1]; P = print
def load(n):
    f = f"{D}/sub_{n}.json"; return json.load(open(f)) if os.path.exists(f) else None
f2 = lambda x: "  nan" if x is None or x != x else f"{x:5.2f}"
f3 = lambda x: "   nan" if x is None or x != x else f"{x:6.3f}"
row = lambda xs, f=f3: " ".join(f(x) for x in xs)
POS = ["a1", "a2", "a3", "a4", "op", "b1", "b2", "b3", "b4", "end", "nl", "start", "asst", "nl", "The", "answ", "is", "sp23"]
def lab(p, neg):
    if p < 24: return POS[p - 6]
    if neg: return "'-'" if p == 24 else f"c{p - 24}"
    return f"c{p - 23}"

# ------------------------------------------------------------------ behaviour
b = load("beh")
if b:
    P("=" * 100); P("1. BEHAVIOUR, teacher-forced (the right earlier answer tokens are given). 4-digit minus 4-digit with a 4-digit result,", b["n"], "prompts.")
    P("   Accuracy of each answer digit (argmax among the ten digit tokens). pos = a > b, neg = a < b.")
    C = np.array(b["c"]); BN = np.array(b["bin"]); CP = np.array(b["comp"]); N = len(C); NEG = np.arange(N) >= N // 2
    A = np.array([[int(x) for x in str(v)] for v in b["a"]]); B = np.array([[int(x) for x in str(v)] for v in b["b"]])
    P(f"   {'model':6s} | pos: digit 1..4            | neg: digit 1..4            | '-' written first: pos, neg | free-running val accuracy sub_pos, sub_neg")
    for k, m in b["models"].items():
        v = b["val"].get(k, {}); P(f"   {k:6s} | {row(m['digit']['acc'][0])} | {row(m['digit']['acc'][1])} | {row(m['minus_rate'])} | {f3(v.get('sub_pos'))} {f3(v.get('sub_neg'))}")
    P("\n   By the borrow into that place (digits 1..3; digit 4 never has one). Columns: no borrow pos, borrow pos, no borrow neg, borrow neg")
    for k, m in b["models"].items():
        bb = m["digit"]["by_borrow"]; P(f"   {k:6s} | " + " | ".join(f"digit {j + 1}: {f3(bb['0'][0][j])} {f3(bb['1'][0][j])} {f3(bb['0'][1][j])} {f3(bb['1'][1][j])}" for j in range(3)))
    P("\n   Kinds of error (share of all prompts, digits 1..4). +1: one too high (a borrow was missed), -1: one too low (a borrow too many), comp: the digit of 10000-|a-b| (subtracted the wrong way round), other")
    for k, m in b["models"].items():
        pr = np.array(m["pred"]); out = []
        for ng in (False, True):
            s = NEG == ng; e = pr[s] != C[s]; up = (pr[s] == (C[s] + 1) % 10); dn = (pr[s] == (C[s] - 1) % 10); cp = (pr[s] == CP[s]) & e & ~up & ~dn; ot = e & ~up & ~dn & ~cp
            out.append(" ".join(f"d{j + 1}: +1 {up[:, j].mean():.3f} -1 {dn[:, j].mean():.3f} comp {cp[:, j].mean():.3f} other {ot[:, j].mean():.3f}" for j in range(4)))
        P(f"   {k:6s} pos | {out[0]}"); P(f"   {'':6s} neg | {out[1]}")
    P("\n   Errors by how far the borrow has to travel. chain = number of tied places directly to the right of place j (a_(j+1) = b_(j+1), ...). Accuracy of digit j, all j with a place to the right, [chain 0, chain 1, chain 2+] and n")
    ch = np.zeros((N, 4), int)
    for j in range(3):
        c = np.zeros(N, int); alive = np.ones(N, bool)
        for q in range(j + 1, 4): alive &= A[:, q] == B[:, q]; c += alive
        ch[:, j] = c
    for k, m in b["models"].items():
        ok = np.array(m["pred"]) == C; o = []
        for lo, hi in ((0, 0), (1, 1), (2, 9)):
            s = (ch[:, :3] >= lo) & (ch[:, :3] <= hi); o.append(f"{ok[:, :3][s].mean():.3f} (n {s.sum()})")
        P(f"   {k:6s} | " + " | ".join(o))
    P("\n   Wrong sign prefix. 'pos prompts, minus forced': a > b but a '-' is put in front. 'neg prompts, no minus': a < b but the '-' is left out. Does digit j still follow |a-b|, or the complement 10000-|a-b|?")
    for k, m in b["models"].items():
        for nm, w in m["wrong_prefix"].items(): P(f"   {k:6s} {nm:26s} follows |a-b| {row(w['follows |a-b|'])} | complement {row(w['follows the complement 10000-|a-b|'])}")

# ------------------------------------------------------------------ training by position
t = load("train")
if t:
    P("\n" + "=" * 100); P("2. WHERE TRAINING'S WEIGHT CHANGE MATTERS. base + change at some positions / layers / module types, and G minus the change there.", t["n"], "prompts.")
    P(f"   {'run':78s} | pos digit 1..4            | neg digit 1..4            | '-' first pos, neg")
    for k, m in t["runs"].items(): P(f"   {k:78s} | {row(m['acc'][0])} | {row(m['acc'][1])} | {row(m['minus_rate'])}")

# ------------------------------------------------------------------ comparator codes at b_k
f = load("feat")
if f:
    P("\n" + "=" * 100); P("3. ARE THE COMPARATOR'S CODES AT b_k USED BY THE DIGITS?", f["n"], "prompts. share of prompts with a valid transplant target per place:", f["transplant_valid"])
    for key, m in f["models"].items():
        P(f"\n MODEL {key}. intact: digit acc pos {row(m['none']['acc'][0])} | neg {row(m['none']['acc'][1])} | '-' {row(m['none']['minus_rate'])}")
        P("  what b_k holds about a_k on these prompts (energies): R total | equal | step | clock (after equal and step) | Fourier modes 1..5 | b_k alone | clock dims")
        for kk, tb in m["tables"].items(): P(f"    {kk:8s} {f2(tb['R total'])} | {f2(tb['equal'])} | {f2(tb['step'])} | {f2(tb['clock after equal and step are removed'])} | {row(tb['four'], f2)} | {f2(tb['b_k alone (for scale)'])} | {tb['clock dims']}")
        P("  removing a code at b_k: change of the digit accuracy (points), pos digit 1..4 | neg digit 1..4 | '-' on neg")
        for kk, ab in m["ablate"].items():
            for nm, o in ab.items():
                d0 = [100 * (o["acc"][0][j] - m["none"]["acc"][0][j]) for j in range(4)]; d1 = [100 * (o["acc"][1][j] - m["none"]["acc"][1][j]) for j in range(4)]
                P(f"    {kk:8s} {nm:36s} {' '.join(f'{x:+6.1f}' for x in d0)} | {' '.join(f'{x:+6.1f}' for x in d1)} | {f3(o['minus_rate'][1])}")
        P("  transplant: b_k gets the code of another a_k. Share of prompts whose answer digit k moves to the digit of the new a_k [pos, neg] | stays [pos, neg] | size of the transplant (share of the cell-mean difference)")
        for kk, tr in m["transplant"].items():
            for nm, o in tr.items(): P(f"    {kk:8s} {nm:36s} {row(o['to the new digit'])} | {row(o['stays'])} | {f3(o['share of the cell-mean difference'])}")
        P("  flipping the sign verdict at b_1: digit acc pos | neg | follows the complement pos | neg | '-' first pos, neg")
        for kk, fl in m["flip"].items():
            for nm, o in fl.items(): P(f"    {kk:5s} {nm:32s} {row(o['acc'][0])} | {row(o['acc'][1])} | {row(o['comp'][0])} | {row(o['comp'][1])} | {row(o['minus_rate'])}")

# ------------------------------------------------------------------ probes
pb = load("probe")
if pb:
    P("\n" + "=" * 100); P("4. LINEAR PROBES (test accuracy).", pb["n"], "prompts. Majority baselines at P_j:", pb["majority_P"][0])
    for key, m in pb["models"].items():
        P(f"\n MODEL {key}. At P_j (the position that predicts answer digit j), by hidden index 0..24 (index l = after layer l-1; 24 is after the final norm)")
        for j in range(4):
            for tg in m["P"][j][0]:
                P(f"    digit {j + 1} {tg:14s} " + " ".join(f"{m['P'][j][l][tg]:.2f}" for l in range(25)))
        P("  At the operand tokens (columns a1 a2 a3 a4 op b1 b2 b3 b4), hidden index 4, 8, 12, 16: answer digit c_k, borrow into k, d_k = (b_k-a_k) mod 10, s_k = sign(b_k-a_k)")
        for l in (4, 8, 12, 16):
            for tg in ("c1", "c2", "c3", "c4", "bin1", "bin2", "bin3", "d2", "d3", "s2", "s3", "sign"):
                P(f"    h{l:<2d} {tg:5s} " + " ".join(f"{m['O'][l][p][tg]:.2f}" for p in range(9)))
        P("  At the template tokens (columns end nl start asst nl The answer is sp23), hidden index", pb["layers_template"])
        for i, l in enumerate(pb["layers_template"]):
            if l not in (8, 12, 16, 20, 24): continue
            for tg in ("c1", "c2", "c3", "c4", "bin1", "bin2", "bin3", "sign"):
                P(f"    h{l:<2d} {tg:5s} " + " ".join(f"{m['T'][i][p][tg]:.2f}" for p in range(9)))
        P("  Fourier spectrum of the class means at P_j (share of the variance between the ten classes in modes 1..5 of the label mod 10), hidden index", pb["gram_layers"])
        def spec(G):
            G = np.array(G); n = len(G); k = np.arange(n); out = []
            for fq in range(1, 6):
                c, s = np.cos(2 * np.pi * fq * k / n), np.sin(2 * np.pi * fq * k / n); c /= np.linalg.norm(c); e = c @ G @ c
                if fq < 5: s /= np.linalg.norm(s); e += s @ G @ s
                out.append(e / np.trace(G))
            return out
        for nm, gs in m["gram"].items():
            P(f"    {nm:12s} " + " | ".join(" ".join(f"{x:.2f}" for x in spec(g)) for g in gs))

# ------------------------------------------------------------------ where
import glob
w = None
for f in sorted(glob.glob(f"{D}/sub_where*.json")):                                       # sub_where.json (base, G6), sub_where_G50.json and the sign files sub_where_sign*.json are merged
    x = json.load(open(f))
    if w is None: w = x
    else:
        for k, v in x["models"].items(): w["models"].setdefault(k, {}).update(v)
if w:
    P("\n" + "=" * 100); P("5. WHERE THE ANSWER DIGIT COMES FROM. Pairs of prompts that differ in one operand digit;", w["n"], "pairs per condition.", w["note"])
    P("   condition = kind | answer digit j | sign. digA / digB: a_j / b_j changes. bor / borB: a_(j+1) / b_(j+1) changes and flips the borrow into j. borc: borrow through a tied place j+1.")
    P("   sgnA / sgnB: only a_1 / b_1 changes and flips which number is larger; both prompts carry '-' and the clean prompt's earlier answer digits, so digit j can change only through the sign.")
    for key, m in w["models"].items():
        P(f"\n MODEL {key}")
        for cn, o in m.items():
            kind, j, sg = cn.split("|"); j = int(j); neg = sg == "neg" or kind.startswith("sgn"); Pp = o["P"]
            P(f"\n  -- {key} {cn}: example {o['example']}, logit gap {o['gap']}, digit accuracy clean / other {o['digit acc clean, corrupted']}")
            cols = o["resid_cols"]; P("     residual stream patched at one position (rows: hidden index; columns: token)"); P("          " + " ".join(f"{lab(p, neg):>5s}" for p in cols))
            for l, r in o["resid"].items():
                if max(abs(x) for x in r) >= 0.05: P(f"     h{int(l):<3d} " + " ".join(f"{x:5.2f}" if abs(x) >= 0.03 else "    ." for x in r))
            H = np.array(o["head_at_P"]); top = np.argsort(-np.abs(H).ravel())[:10]
            P("     heads swapped at P (top 10): " + ", ".join(f"{i // 14}.{i % 14} {H.ravel()[i]:+.2f}" for i in top) + f" | sum of all heads {H.sum():.2f}; by layer: " + " ".join(f"{l}:{H[l].sum():.2f}" for l in range(24) if abs(H[l].sum()) >= 0.05))
            for hn, at in o["attn_from_P"].items():
                idx = np.argsort(-np.array(at))[:4]; l_, h_ = hn.split(".")
                if abs(H[int(l_), int(h_)]) >= 0.03: P(f"       head {hn:6s} effect {H[int(l_), int(h_)]:+.2f}, attention from P: " + ", ".join(f"{lab(i, neg) if i >= 6 else 'pre'} {at[i]:.2f}" for i in idx))
            if "mlp_at_P" in o:
                P("     MLP swapped at P, by layer:        " + " ".join(f"{l}:{v:.2f}" for l, v in o["mlp_at_P"].items() if abs(v) >= 0.03))
                P("     attention layer swapped at P:      " + " ".join(f"{l}:{v:.2f}" for l, v in o["attn_layer_at_P"].items() if abs(v) >= 0.03))
            if "edge" in o:
                P("     value patching on attention edges: " + "; ".join(f"{k} {v:.2f}" for k, v in o["edge"].items()))
                P("     P reads the operands, by layer:    " + " ".join(f"{l}:{v[0]:.2f}" for l, v in o["edge_layer"].items() if abs(v[0]) >= 0.03))
                P("     P reads positions 15..P-1, by layer: " + " ".join(f"{l}:{v[1]:.2f}" for l, v in o["edge_layer"].items() if abs(v[1]) >= 0.03))
                for nm in o["up_pos"]:
                    a = " ".join(f"{l}:{v:.2f}" for l, v in o["up_mlp"][nm].items() if abs(v) >= 0.05); c = " ".join(f"{l}:{v:.2f}" for l, v in o["up_attn"][nm].items() if abs(v) >= 0.05)
                    if a or c: P(f"     upstream at {nm:22s} MLP {a or '-'} | attention layer {c or '-'}")
                if "up_head_multi" in o:
                    for nm, hm in o["up_head_multi"].items():
                        Hu = np.array(hm); tu = np.argsort(-np.abs(Hu).ravel())[:6]; P(f"     upstream heads at {nm} (top 6): " + ", ".join(f"{i // 14}.{i % 14} {Hu.ravel()[i]:+.2f}" for i in tu) + f" | sum {Hu.sum():.2f}")
                else:
                    Hu = np.array(o["up_head"]); tu = np.argsort(-np.abs(Hu).ravel())[:5]
                    P(f"     upstream heads at position {lab(o['up_head_pos'], neg)} (layers 6-13, top 5): " + ", ".join(f"{i // 14}.{i % 14} {Hu.ravel()[i]:+.2f}" for i in tu))
    # how similar are the head maps of the models
    keys = list(w["models"]); P("\n  Correlation between models of the head-swap map at P (336 heads), per condition")
    for cn in w["models"][keys[0]]:
        if all(cn in w["models"][k] for k in keys): P(f"    {cn:14s} " + " ".join(f"{a}~{c}: {np.corrcoef(np.array(w['models'][a][cn]['head_at_P']).ravel(), np.array(w['models'][c][cn]['head_at_P']).ravel())[0, 1]:.2f}" for i, a in enumerate(keys) for c in keys[i + 1:]))
