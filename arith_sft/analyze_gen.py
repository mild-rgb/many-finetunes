"""Text summary of the gen_circuit.py results.  python analyze_gen.py DIR > gen_summary.txt   (DIR holds gen_beh.json, gen_where*.json, gen_spec.json, gen_train.json)"""
import sys, os, json, glob
import numpy as np
D = sys.argv[1]; P = print
def load(n):
    w = None
    for f in sorted(glob.glob(f"{D}/gen_{n}*.json")):
        x = json.load(open(f))
        if w is None: w = x
        else:
            for k, v in x["models"].items(): w["models"].setdefault(k, {}).update(v)
    return w
g = lambda d, k: d.get(k, [float("nan"), 0])[0]
f3 = lambda x: "  nan" if x != x else f"{x:5.3f}"

# ------------------------------------------------------------------ behaviour
b = load("beh")
if b:
    MS = list(b["models"]); sets = list(b["models"][MS[0]])
    P("=" * 110); P("1. BEHAVIOUR, teacher-forced.", b["n"], "prompts per set.", b["note"]); P("   exact = every answer token right (argmax over the vocabulary) and the model stops after the last digit. pos / neg = sign of the result.")
    P(f"   {'set':10s} " + " | ".join(f"{m:>11s}" for m in MS) + "    (exact, pos then neg)")
    for s in sets: P(f"   {s:10s} " + " | ".join(f"{f3(g(b['models'][m][s].get('pos', {}), 'exact'))} {f3(g(b['models'][m][s].get('neg', {}), 'exact'))}" for m in MS))
    P("\n   Per place from the right (p0 = units), accuracy of the answer digit. Rows: set, sign; one block per model")
    for m in MS:
        P(f"   -- {m}")
        for s in sets:
            for sg in ("pos", "neg"):
                d = b["models"][m][s].get(sg)
                if not d: continue
                ps = sorted([k for k in d if k[0] == "p"], key=lambda k: -int(k[1:]))
                P(f"   {s:10s} {sg} " + " ".join(f"{k}:{d[k][0]:.3f}" for k in ps) + f" | sign {g(d, 'sign'):.3f} stop {g(d, 'stop'):.3f} | borrow/carry into the place no/yes {g(d, 'fl0'):.3f} {g(d, 'fl1'):.3f} | chain 0/1/2+ {g(d, 'chain0'):.3f} {g(d, 'chain1'):.3f} {g(d, 'chain2'):.3f} (n {d.get('chain1', [0, 0])[1]}, {d.get('chain2', [0, 0])[1]})"
                  + f" | err +1 {g(d, 'err+1'):.3f} -1 {g(d, 'err-1'):.3f} other {g(d, 'err_other'):.3f}")
    P("\n   By number of result digits (Lr): exact and accuracy of each answer digit from the left. Only groups with 30 or more prompts")
    for m in MS:
        P(f"   -- {m}")
        for s in sets:
            for k, d in sorted(b["models"][m][s].items()):
                if "|Lr" not in k or d["exact"][1] < 30: continue
                P(f"   {s:10s} {k:9s} n {d['exact'][1]:4d} exact {d['exact'][0]:.3f} sign {d['sign'][0]:.3f} stop {d['stop'][0]:.3f} digits " + " ".join(f"{d[i][0]:.3f}" for i in sorted([x for x in d if x[0] == 'i'], key=lambda x: int(x[1:]))))

# ------------------------------------------------------------------ train
t = load("train") if glob.glob(f"{D}/gen_train*.json") else None
if glob.glob(f"{D}/gen_train*.json"):
    t = json.load(open(sorted(glob.glob(f"{D}/gen_train*.json"))[0]))
    P("\n" + "=" * 110); P("2. WHERE TRAINING'S WEIGHT CHANGE MATTERS (G50 - base applied at some positions).", t["n"], "prompts per set. Columns: exact, sign, then digits from the left; pos | neg")
    for nm, r in t["runs"].items():
        P(f"   {nm:75s} " + " | ".join(f"{sg} ex {d.get('exact', float('nan')):.3f} sg {d.get('sign', float('nan')):.3f} " + " ".join(f"{d[k]:.3f}" for k in sorted([x for x in d if x[0] == 'i'], key=lambda x: int(x[1:]))) for sg, d in r.items()))

# ------------------------------------------------------------------ spec
if glob.glob(f"{D}/gen_spec*.json"):
    s = load("spec"); LL = s["layers"]
    P("\n" + "=" * 110); P("3. ADDITION 4+4 (4-digit result): the code of the digit at P.", s["n"], "prompts. Hidden index", LL, "(index l = after layer l-1)")
    def spec(G):
        G = np.array(G); n = len(G); k = np.arange(n); out = []
        for fq in range(1, 6):
            c, sn = np.cos(2 * np.pi * fq * k / n), np.sin(2 * np.pi * fq * k / n); c /= np.linalg.norm(c); e = c @ G @ c
            if fq < 5: sn /= np.linalg.norm(sn); e += sn @ G @ sn
            out.append(e / max(np.trace(G), 1e-9))
        return out
    for key, m in s["models"].items():
        P(f" MODEL {key}: digit accuracy {m['acc']}"); P("  probes (test accuracy) by hidden index; i = answer digit from the left")
        for nm, v in m["probe"].items(): P(f"    {nm:10s} " + " ".join(f"{x:.2f}" for x in v))
        P("  Fourier spectrum of the ten class means (modes 1..5), per hidden index. s = (a_j + b_j) mod 10, c = answer digit, a, b = operand digits")
        for nm, gs in m["gram"].items(): P(f"    {nm:6s} " + " | ".join(" ".join(f"{x:.2f}" for x in spec(G_)) for G_ in gs))

# ------------------------------------------------------------------ where
w = load("where")
def lab(q, o):
    na, nb, LAST = o["na"], o["nb"], o["LAST"]
    if q < 6: return "pre"
    if q < 6 + na: return f"a.p{na - 1 - (q - 6)}"
    if q == 6 + na: return "op"
    if q < 7 + na + nb: return f"b.p{nb - 1 - (q - 7 - na)}"
    if q < LAST: return ["end", "nl", "start", "asst", "nl", "The", "answ", "is"][q - (LAST - 8)]
    return f"ans{q - LAST}"
if w:
    P("\n" + "=" * 110); P("4. WHERE THE ANSWER DIGIT COMES FROM.", w["n"], "pairs per condition.", w["note"])
    P("   condition = set | kind | place p of the answer digit (from the right) | sign. digA / digB: the operand digit at place p changes. lowA / lowB: the digit at place p-1 changes and flips the borrow / carry.")
    P("   chain: place p-1 passes the borrow / carry on, place p-2 changes. sgnA / sgnB: first digit flips which number is larger. ovA / ovB: first digit flips whether the sum has an extra digit. op: the operator is swapped.")
    P("   Token labels: a.p2 = a's digit at place 2, b.p0 = b's units digit, ans0 = the position that writes the first answer token.")
    P("\n  4a. DIGEST, one line per condition and model: logit gap | share that arrives when P reads the changed token directly | top heads swapped at P | top MLPs at P | edges")
    for cn in next(iter(w["models"].values())):
        for key, m in w["models"].items():
            if cn not in m: continue
            o = m[cn]; H = np.array(o["head_at_P"]); top = np.argsort(-np.abs(H).ravel())[:5]; ml = sorted(o["mlp_at_P"].items(), key=lambda kv: -abs(kv[1]))[:3]; e = o["edge"]
            sh = lambda k: f"{e[k]:.2f}" if k in e else "  - "
            P(f"   {cn:24s} {key:5s} gap {o['gap']:6.2f} | direct {sh('P reads the changed token')} | " + ", ".join(f"{i // 14}.{i % 14} {H.ravel()[i]:+.2f}" for i in top) + " | MLP " + " ".join(f"{l}:{v:.2f}" for l, v in ml)
              + f" | P<-a,op {sh('P reads a digits and the operator')} P<-b {sh('P reads b digits')} P<-b.last {sh(chr(80) + ' reads b' + chr(39) + 's last digit')} P<-template {sh('P reads the template')} b<-a,op {sh('b digits read a and the operator')} tmpl<-operands {sh('template and answer positions read the operands')} P<-earlier answer {sh('P reads earlier answer positions')}"
              + "".join(f" | {k}: {v:.2f}" for k, v in e.items() if k in ("P reads a_1 and b_1", "P reads the operator token", "template reads the operands")))
    P("\n  4b. DETAIL")
    for key, m in w["models"].items():
        P(f"\n MODEL {key}")
        for cn, o in m.items():
            H = np.array(o["head_at_P"]); top = np.argsort(-np.abs(H).ravel())[:8]
            P(f"\n  -- {key} {cn}: {o['example']}, P = {lab(o['P'], o)}, changed token {lab(o['src'], o)}, logit gap {o['gap']}, digit accuracy clean / other {o['digit acc clean, corrupted']}")
            for nm, r in o["resid"].items():
                ls = [int(l) for l, v in r.items() if abs(v) >= 0.15]
                P(f"     residual at {nm:24s} ({lab(o['named'][nm], o):6s}): " + (f"carries >= 0.15 at hidden index {min(ls)}..{max(ls)}, max {max(r.values()):.2f}" if ls else "never above 0.15") + " | " + " ".join(f"{l}:{v:.2f}" for l, v in r.items() if int(l) in (8, 10, 12, 14, 15, 16, 17, 18, 20)))
            if "resid_map" in o:
                cols = o["resid_cols"]; P("     residual map (rows: hidden index; columns: token)"); P("          " + " ".join(f"{lab(q, o):>5s}" for q in cols))
                for l, r in o["resid_map"].items():
                    if max(abs(x) for x in r) >= 0.05: P(f"     h{int(l):<3d} " + " ".join(f"{x:5.2f}" if abs(x) >= 0.03 else "    ." for x in r))
            P("     attention layer swapped at P: " + " ".join(f"{l}:{v:.2f}" for l, v in o["attn_layer_at_P"].items() if abs(v) >= 0.05))
            P("     MLP swapped at P:             " + " ".join(f"{l}:{v:.2f}" for l, v in o["mlp_at_P"].items() if abs(v) >= 0.08))
            P("     heads swapped at P (top 8): " + ", ".join(f"{i // 14}.{i % 14} {H.ravel()[i]:+.2f}" for i in top) + " | by layer: " + " ".join(f"{l}:{H[l].sum():.2f}" for l in range(24) if abs(H[l].sum()) >= 0.05))
            for hn, at in o["attn_from_P"].items():
                l_, h_ = map(int, hn.split(".")); idx = np.argsort(-np.array(at))[:3]
                if abs(H[l_, h_]) >= 0.04 or (l_, h_) in ((14, 13), (16, 11), (16, 8), (16, 6), (16, 10)): P(f"       head {hn:6s} effect {H[l_, h_]:+.2f}, attends " + ", ".join(f"{lab(i, o)} {at[i]:.2f}" for i in idx))
            P("     edges: " + "; ".join(f"{k} {v:.2f}" for k, v in o["edge"].items()))
            if "edge_layer" in o:
                P("     P reads the operands, by layer: " + " ".join(f"{l}:{v[0]:.2f}" for l, v in o["edge_layer"].items() if abs(v[0]) >= 0.03) + " | P reads template and earlier answer positions: " + " ".join(f"{l}:{v[1]:.2f}" for l, v in o["edge_layer"].items() if abs(v[1]) >= 0.03))
                for nm in o["up_mlp"]:
                    a = " ".join(f"{l}:{v:.2f}" for l, v in o["up_mlp"][nm].items() if abs(v) >= 0.08); c = " ".join(f"{l}:{v:.2f}" for l, v in o["up_attn"][nm].items() if abs(v) >= 0.08)
                    P(f"     upstream at {nm:8s} MLP {a or '-'} | attention layer {c or '-'}")
                for nm, hm in o["up_head"].items():
                    Hu = np.array(hm); tu = np.argsort(-np.abs(Hu).ravel())[:5]; P(f"     upstream heads at {nm}: " + ", ".join(f"{i // 14}.{i % 14} {Hu.ravel()[i]:+.2f}" for i in tu))
    keys = list(w["models"])
    if len(keys) > 1:
        P("\n  Correlation between models of the head-swap map at P (layers 12-23), per condition")
        for cn in w["models"][keys[0]]:
            if all(cn in w["models"][k] for k in keys): P(f"    {cn:28s} " + " ".join(f"{a}~{c}: {np.corrcoef(np.array(w['models'][a][cn]['head_at_P'])[12:].ravel(), np.array(w['models'][c][cn]['head_at_P'])[12:].ravel())[0, 1]:.3f}" for i, a in enumerate(keys) for c in keys[i + 1:]))

# ------------------------------------------------------------------ align
al = load("align")
if al:
    P("\n" + "=" * 110); P("5. DO THE LAYER 16 HEADS STILL LOOK AT THE RIGHT PLACE?", al["n"], "prompts per set.", al["note"])
    P("   Per answer digit at place p: accuracy | of the wrong digits, the share that equals the right digit of place p+1, of place p-1, is off by one, or is the digit of the other order (b-a for a-b)")
    P("   then per head the attention from P to: a.p  a.p-1  a.p+1 | b.p  b.p-1  b.p+1 | all a digits, all b digits | b's units digit")
    P("\n  5a. DIGEST: mean over the places 1 .. min(na, nb)-1. right = attention on the digit the head should read (16.11: larger.p, 16.8: smaller.p, 16.6: larger.p-1, 16.10: smaller.p-1;")
    P("      larger = a, unless the result is negative or, for addition, a < b). swap = the same place of the other operand. slip = place p+1 of the right operand.")
    for key, m in al["models"].items():
        for nm, G in m.items():
            na, nb = (int(x) for x in nm.split()[0].replace("+", "-").split("-"))
            for sg in sorted({k.split("|")[0] for k in G}):
                ks = [k for k in G if k.startswith(sg + "|") and 1 <= int(k.split("|p")[1]) < min(na, nb)]
                if not ks: continue
                A, B = (3, 0) if sg in ("neg", "a<b") else (0, 3); acc = [G[k]["acc"][0] for k in ks]; col = lambda h, i: np.mean([G[k][h][i] for k in ks])
                e = lambda kk: np.mean([G[k][kk][0] for k in ks if kk in G[k]]) if any(kk in G[k] for k in ks) else float("nan")
                P(f"   {key:5s} {nm:9s} {sg:4s} acc {np.mean(acc):.2f} ({min(acc):.2f}..{max(acc):.2f}) | 16.11 right {col('16.11', A):.2f} swap {col('16.11', B):.2f} slip {col('16.11', A + 2):.2f} | 16.8 right {col('16.8', B):.2f} swap {col('16.8', A):.2f} slip {col('16.8', B + 2):.2f}"
                  + f" | 16.6 right {col('16.6', A + 1):.2f} swap {col('16.6', B + 1):.2f} | 16.10 right {col('16.10', B + 1):.2f} swap {col('16.10', A + 1):.2f} | 14.13 on b's units digit {col('14.13', 8):.2f} | wrong digits: digit of place p+1 {e('err: digit of place p+1'):.2f}, of the other order {e('err: digit of the other order'):.2f}, off by one {e('err: +-1'):.2f}")
    P("\n  5b. DETAIL")
    for key, m in al["models"].items():
        P(f"\n MODEL {key}")
        for nm, G in m.items():
            for gk in sorted(G, key=lambda k: (k.split("|")[0], -int(k.split("|p")[1]))):
                g = G[gk]; e = lambda k: f"{g[k][0]:.2f}" if k in g else " -  "
                P(f"   {nm:9s} {gk:8s} acc {g['acc'][0]:.3f} (n {g['acc'][1]:4d}) | wrong digits: p+1 {e('err: digit of place p+1')} p-1 {e('err: digit of place p-1')} +-1 {e('err: +-1')} other order {e('err: digit of the other order')} | "
                  + " | ".join(f"{h} " + " ".join(f"{x:.2f}" for x in g[h][:3]) + " / " + " ".join(f"{x:.2f}" for x in g[h][3:6]) + f" / {g[h][6]:.2f} {g[h][7]:.2f}" + (f" / units {g[h][8]:.2f}" if h in ("14.13", "22.0") else "") for h in al["heads"]))

# ------------------------------------------------------------------ verdict
vd = load("verdict")
if vd:
    P("\n" + "=" * 110); P("6. IS THE SIGN STILL DECIDED CORRECTLY AT OTHER LENGTHS?", vd["n"], "prompts per sign and set.", vd["note"])
    P("   AUC of LD (negative against positive results) | mean LD of negative results | mean LD of positive results")
    MS = list(vd["models"]); f = lambda x, k=1: "   -  " if x is None else f"{x:6.{k}f}"
    P(f"   {'set':9s} " + " | ".join(f"{m:^22s}" for m in MS))
    for nm in vd["models"][MS[0]]: P(f"   {nm:9s} " + " | ".join(f"{f(vd['models'][m][nm].get('AUC'), 3)} {f(vd['models'][m][nm]['LD neg'])} {f(vd['models'][m][nm]['LD pos'])} " for m in MS))

# ------------------------------------------------------------------ transplant
if glob.glob(f"{D}/gen_transplant*.json"):
    tp = json.load(open(sorted(glob.glob(f"{D}/gen_transplant*.json"))[0]))
    P("\n" + "=" * 110); P("7. DIRECT TEST: A CORRECT VERDICT PUT INTO THE BASE MODEL.", tp["n"], "prompts per sign and set. Hidden index", tp["hidden index"], "(the input of layer 14).", tp["note"])
    P("   verdict direction at b's units digit (from the 5-digit set):", tp.get("direction"))
    P(f"   {'set | run':92s} neg: digit acc, other order, LD | pos: digit acc, other order, LD | AUC | neg digit acc by LD third (low, mid, high)")
    f = lambda x, k=3: "  -  " if x is None else f"{x:.{k}f}"
    for nm, o in tp["runs"].items():
        P(f"   {nm:92s} {f(o['neg']['digit acc'])} {f(o['neg']['other order'])} {f(o['neg']['LD'], 1):>6s} | {f(o['pos']['digit acc'])} {f(o['pos']['other order'])} {f(o['pos']['LD'], 1):>6s} | {f(o['AUC'])} | " + " ".join(f(x) for x in o['neg']['digit acc by LD third (low, mid, high)']))
