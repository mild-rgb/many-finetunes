"""Tables from the outputs of g_diff.py.   Usage: python summarize_gdiff.py IN_DIR [OUT_DIR]
IN_DIR holds results.jsonl, preds.json, gg.json, spectrum.json, ig.json, extra.json, raw.json (as uploaded to gdiff/ on the HF repo).
Writes OUT_DIR/summary.txt (default: IN_DIR). val.jsonl is read from this script's folder.
"""
import os, sys, json, collections
import numpy as np

IN = sys.argv[1]; OUT = sys.argv[2] if len(sys.argv) > 2 else IN
HERE = os.path.dirname(os.path.abspath(__file__))
val = [json.loads(l) for l in open(f"{HERE}/val.jsonl")]
R = {}
for l in open(f"{IN}/results.jsonl"):
    r = json.loads(l); r["ok"] = np.unpackbits(np.frombuffer(bytes.fromhex(r["bits"]), dtype=np.uint8))[:len(val)].astype(bool); R[r["key"]] = r
STEPS = [3, 6, 12, 25, 50]; TYPES = ["q", "k", "v", "o", "gate", "up", "down"]
GROUPS = ["add", "sub_pos", "sub_neg", "mul", "div"]
lines = []
def P(*a):
    s = " ".join(str(x) for x in a); print(s); lines.append(s)
def A(key, g=None):
    """Accuracy in percent of one evaluated model (overall or on one question group); NaN if it was not run."""
    if key not in R: return float("nan")
    return 100 * (R[key]["acc"] if g is None else R[key]["acc_g"][g])
def N(key, g=None):
    if key not in R: return float("nan")
    return R[key]["nll"] if g is None else R[key]["nll_g"][g]
def row(label, key, w=34): return f"{label:{w}s} {A(key):5.1f}  | " + " ".join(f"{A(key, g):5.1f}" for g in GROUPS) + f" | {N(key):6.3f}"
HEAD = lambda w=34: f"{'':{w}s}   all  |   add  sub+  sub-   mul   div |   loss"
def se_diff(k1, k2):
    """Standard error (points) of the accuracy difference between two models scored on the same questions."""
    d = R[k1]["ok"].astype(float) - R[k2]["ok"].astype(float); return 100 * d.std() / np.sqrt(len(d))
GS = lambda s: "base" if s == 0 else f"G{s}"

P("=" * 100); P("0. Reference: the base model and the five G's (accuracy %, 2,000 validation questions; loss = -log P(right answer))"); P("=" * 100)
P(HEAD()); P(row("base", "base"))
for s in STEPS: P(row(f"G at {s} steps", f"G{s}"))
P(f"standard error of a difference between two models on the same questions: e.g. G50 vs G25 {se_diff('G50', 'G25'):.2f}, G6 vs G3 {se_diff('G6', 'G3'):.2f} points")

if os.path.exists(f"{IN}/preds.json"):
    PR = json.load(open(f"{IN}/preds.json"))
    P(); P("=" * 100); P("1. What the model writes on the 253 subtraction questions with a negative answer"); P("=" * 100)
    neg = [i for i, r in enumerate(val) if r["op"] == "-" and r["ans"] < 0]
    cats = ["right", "right digits, no minus", "wrong digits, no minus", "minus, wrong digits"]
    P(f"{'':16s}" + "".join(f"{c:>26s}" for c in cats))
    for k in ["base"] + [f"G{s}" for s in STEPS]:
        c = collections.Counter()
        for i in neg:
            p, a = PR[k][i], val[i]["ans"]
            c["right" if p == a else "right digits, no minus" if p == -a else "minus, wrong digits" if (p is not None and p < 0) else "wrong digits, no minus"] += 1
        P(f"{k:16s}" + "".join(f"{c[x]:26d}" for x in cats))
    pos = [i for i, r in enumerate(val) if r["ans"] >= 0]
    P("minus signs written on the 1,747 questions whose answer is not negative: " + ", ".join(f"{k} {sum(1 for i in pos if PR[k][i] is not None and PR[k][i] < 0)}" for k in PR))

P(); P("=" * 100); P("2. Direction versus size: direction of the row's G, each module rescaled to the size it has in the column's G"); P("=" * 100)
for g, title in [(None, "all questions"), ("sub_neg", "subtraction with a negative answer"), ("mul", "multiplication")]:
    P(f"accuracy %, {title}"); P("direction \\ size " + "".join(f"{s:>7d}" for s in STEPS))
    for d in STEPS: P(f"{d:>16d} " + "".join(f"{A(f'G{d}' if d == s else f'dirsize|dir={d}|size={s}', g):7.1f}" for s in STEPS))
P("G_s split per module into the part along G_50 and the rest (coefficients from noise-corrected inner products):")
P(HEAD(44))
for s in [3, 6, 12, 25]:
    P(row(f"G{s}", f"G{s}", 44)); P(row(f"  part of G{s} along G50", f"par|{s}", 44)); P(row(f"  rest of G{s} (orthogonal to G50)", f"perp|{s}", 44))
    P(row(f"  G50 + that rest", f"G50+perp|{s}", 44)); P(row(f"  G50 minus its part along G{s} (new part)", f"new|{s}", 44)); P(row(f"  part of G50 along G{s}", f"old|{s}", 44))
P(row("G50", "G50", 44))

P(); P("=" * 100); P("3. Paths: base + (1 - t) G_a + t G_b"); P("=" * 100)
P(HEAD(28))
for a, b, ts in [(3, 50, [0, 0.125, 0.25, 0.375, 0.5, 0.625, 0.75, 0.875, 1, 1.25, 1.5])] + [(a, b, [0, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]) for a, b in [(3, 6), (6, 12), (12, 25), (25, 50)]]:
    for t in ts: P(row(f"G{a} -> G{b}  t = {t:g}", f"G{a}" if t == 0 else f"G{b}" if t == 1 else f"line|{a}>{b}|t={t:g}", 28))
    P()
P("A leg on its own (base + G_b - G_a), and G50 with one leg taken out:"); P(HEAD(28))
for a, b in [(3, 6), (6, 12), (12, 25), (25, 50), (3, 50), (6, 50), (12, 50)]: P(row(f"only G{b} - G{a}", f"inc|{a}>{b}", 28))
P(row("only G3 (the first leg)", "G3", 28))
for a, b in [(3, 6), (6, 12), (12, 25), (25, 50)]: P(row(f"G50 without (G{b} - G{a})", f"drop|{a}>{b}", 28))
P(row("G50 without G3", "inc|3>50", 28))

if os.path.exists(f"{IN}/gg.json"):
    gj = json.load(open(f"{IN}/gg.json")); names = gj["names"]; gg = {k: np.array(v) for k, v in gj["gg"].items()}
    def ip(s, t, idx=slice(None)): return 0.0 if 0 in (s, t) else gg[f"{min(s, t)},{max(s, t)}"][idx].sum()
    legs = [(0, 3), (3, 6), (6, 12), (12, 25), (25, 50)]
    def lip(l1, l2, idx=slice(None)): (a, b), (c, d) = l1, l2; return ip(b, d, idx) - ip(b, c, idx) - ip(a, d, idx) + ip(a, c, idx)
    P("Geometry of the legs (noise-corrected): size relative to |G50|, and cosine between legs")
    P(f"{'leg':>10s} {'size':>6s}  " + "".join(f"{f'{a}>{b}':>8s}" for a, b in legs))
    for l1 in legs: P(f"{f'{l1[0]}>{l1[1]}':>10s} {np.sqrt(lip(l1, l1) / ip(50, 50)):6.3f}  " + "".join(f"{lip(l1, l2) / np.sqrt(lip(l1, l1) * lip(l2, l2)):8.3f}" for l2 in legs))
    TY = np.array([n.split(".")[-1].replace("_proj", "") for n in names]); LY = np.array([int(n.split(".")[1]) for n in names])
    P("By layer type: share of |G50|^2, cosine(G3, G50), |G3|/|G50|, cosine(G3, G6), cosine(G6, G50)")
    for t in TYPES:
        i = TY == t; c = lambda s, u: ip(s, u, i) / np.sqrt(ip(s, s, i) * ip(u, u, i))
        P(f"{t:>6s}  {ip(50, 50, i) / ip(50, 50):6.3f}  {c(3, 50):6.3f}  {np.sqrt(ip(3, 3, i) / ip(50, 50, i)):6.3f}  {c(3, 6):6.3f}  {c(6, 50):6.3f}")

def swap_tables():
    P(); P("=" * 100); P("4. Module swaps. 'in': the selected modules from G_hi, the rest from G_lo. 'out': the reverse."); P("=" * 100)
    for lo, hi in [(3, 50), (3, 6), (6, 50)]:
        if f"swap|{lo}>{hi}|in|T=q" not in R: continue
        P(f"--- G{lo} -> G{hi}:   G{lo} {A(f'G{lo}'):.1f}   G{hi} {A(f'G{hi}'):.1f}   (sub- {A(f'G{lo}', 'sub_neg'):.1f} -> {A(f'G{hi}', 'sub_neg'):.1f})")
        P(f"{'modules taken from the other G':34s} {'in: all':>8s} {'sub-':>6s} {'mul':>6s} {'loss':>7s}   {'out: all':>8s} {'sub-':>6s} {'mul':>6s} {'loss':>7s}")
        for tag in [f"T={t}" for t in TYPES] + ["T=attn", "T=mlp", "T=qk", "T=vo", "T=gateup"] + [f"L<{k}" for k in (4, 8, 12, 16, 20)] + [f"L={l}" for l in range(24)]:
            i, o = f"swap|{lo}>{hi}|in|{tag}", f"swap|{lo}>{hi}|out|{tag}"
            P(f"{tag:34s} {A(i):8.1f} {A(i, 'sub_neg'):6.1f} {A(i, 'mul'):6.1f} {N(i):7.3f}   {A(o):8.1f} {A(o, 'sub_neg'):6.1f} {A(o, 'mul'):6.1f} {N(o):7.3f}")
        if f"swap|{lo}>{hi}|in|T=q,L=0-7" in R:
            for g, title in [(None, "all questions"), ("sub_neg", "subtraction with a negative answer")]:
                P(f"one layer type in one third of the layers taken from G{hi} (accuracy %, {title}):")
                P(f"{'':8s}" + "".join(f"{t:>7s}" for t in TYPES))
                for a in (0, 8, 16): P(f"L{a:02d}-{a + 7:02d}  " + "".join(f"{A(f'swap|{lo}>{hi}|in|T={t},L={a}-{a + 7}', g):7.1f}" for t in TYPES))
swap_tables()

def lowrank_tables():
    if "rank|G50|top1" not in R: return
    KS = [1, 2, 4, 8, 16, 32, 64, 128]
    P(); P("=" * 100); P("5. Singular directions (per module). Accuracy % when only some directions are kept."); P("=" * 100)
    P(f"{'':44s}" + "".join(f"{k:>7d}" for k in KS) + "    all")
    for g, t in [(None, "all"), ("sub_neg", "sub-"), ("mul", "mul")]:
        for s in [3, 6, 50]: P(f"{f'top-k directions of G{s} ({t})':44s}" + "".join(f"{A(f'rank|G{s}|top{k}', g):7.1f}" for k in KS) + f"{A(f'G{s}', g):7.1f}")
        P(f"{f'G50 without its top-k directions ({t})':44s}" + "".join(f"{A(f'rank|G50|drop{k}', g):7.1f}" for k in KS) + f"{A('base', g):7.1f}")
        for a, b in [(3, 50), (3, 6)]:
            P(f"{f'G{a} + top-k of (G{b} - G{a}) ({t})':44s}" + "".join(f"{A(f'addtop|{a}>{b}|k={k}', g):7.1f}" for k in KS) + f"{A(f'G{b}', g):7.1f}")
            P(f"{f'G{b} - top-k of (G{b} - G{a}) ({t})':44s}" + "".join(f"{A(f'addrest|{a}>{b}|k={k}', g):7.1f}" for k in KS) + f"{A(f'G{a}', g):7.1f}")
        P()
    P("Directions of one G with the strengths (singular values) of another, top 128 per module:"); P(HEAD(44))
    for vec, valt in [(3, 50), (50, 3), (6, 50), (50, 6), (3, 6), (6, 3)]: P(row(f"directions of G{vec}, strengths of G{valt}", f"transplant|vec={vec}|val={valt}", 44))
    P("Part of one G inside / outside the top-k row and column spaces of another:"); P(HEAD(44))
    for s, basis in [(3, 50), (6, 50), (50, 3), (50, 6)]:
        for k in [16, 64, 128]:
            P(row(f"G{s} inside top-{k} space of G{basis}", f"proj|G{s}|in G{basis} top{k}", 44)); P(row(f"G{s} outside top-{k} space of G{basis}", f"proj|G{s}|outside G{basis} top{k}", 44))
lowrank_tables()

if os.path.exists(f"{IN}/spectrum.json"):
    sp = json.load(open(f"{IN}/spectrum.json")); names = sp["names"]; TY = np.array([n.split(".")[-1].replace("_proj", "") for n in names])
    P(); P("=" * 100); P("6. Spectra (no model runs)"); P("=" * 100)
    P("Share of |G|^2 in the top-k singular directions, median over modules (noise in the mean sits in the tail and lowers these):")
    P(f"{'steps':>6s}" + "".join(f"{f'top {k}':>9s}" for k in [1, 2, 4, 8, 16, 64]))
    for s in STEPS:
        sv = np.array(sp["svals"][str(s)]) ** 2; e = np.array(sp["energy"][str(s)])[:, None]; cs = np.cumsum(sv, 1) / e
        P(f"{s:>6d}" + "".join(f"{np.median(cs[:, k - 1]):9.3f}" for k in [1, 2, 4, 8, 16, 64]))
    P("Same for the top-1 direction, by layer type:"); P(f"{'steps':>6s}" + "".join(f"{t:>8s}" for t in TYPES))
    for s in STEPS:
        sv = np.array(sp["svals"][str(s)]) ** 2; e = np.array(sp["energy"][str(s)])
        P(f"{s:>6d}" + "".join(f"{np.median((sv[:, 0] / e)[TY == t]):8.3f}" for t in TYPES))
    P("Reliability of singular direction i (found in the even-seed half, measured in the odd-seed half; 1 = real, 0 = noise), median over modules:")
    idx = [0, 1, 2, 3, 7, 15, 31, 63]; P(f"{'matrix':>10s}" + "".join(f"{f'i={i + 1}':>8s}" for i in idx))
    for tag, v in sp["reliab"].items():
        v = np.array(v); P(f"{tag:>10s}" + "".join(f"{np.median(v[:, i]):8.3f}" for i in idx))
    P("Growth: strength of the i-th direction of G50 inside G_s, as a fraction of its strength in G50 (median over modules):")
    P(f"{'steps':>6s}" + "".join(f"{f'i={i + 1}':>8s}" for i in idx))
    g50 = np.array(sp["growth"]["50"]["50"])
    for s in STEPS: P(f"{s:>6d}" + "".join(f"{np.median(np.array(sp['growth']['50'][str(s)])[:, i] / g50[:, i]):8.3f}" for i in idx))
    P("Share of |G_s|^2 inside the top-k row and column spaces of G50 / of G3 (median over modules):")
    ks = sp["ks"]; P(f"{'':22s}" + "".join(f"{f'k={k}':>8s}" for k in ks))
    for basis in ["50", "3"]:
        for s in STEPS: P(f"{f'G{s} in space of G{basis}':22s}" + "".join(f"{np.median(np.array(sp['capture'][basis][str(s)])[:, j]):8.3f}" for j in range(len(ks))))

if os.path.exists(f"{IN}/ig.json"):
    ig = json.load(open(f"{IN}/ig.json")); names = json.load(open(f"{IN}/gg.json"))["names"]
    TY = np.array([n.split(".")[-1].replace("_proj", "") for n in names]); LY = np.array([int(n.split(".")[1]) for n in names])
    P(); P("=" * 100); P("7. Integrated gradients along the path G_a -> G_b (loss on 2,000 training questions outside the validation set)"); P("=" * 100)
    for key, r in ig.items():
        ntot = sum(r["n"].values()); w = {g: r["n"][g] / ntot for g in GROUPS}
        am = {g: np.array(r["mod"][g]) for g in GROUPS}; am["all"] = sum(w[g] * am[g] for g in GROUPS)
        dL = {g: r["L1"][g] - r["L0"][g] for g in GROUPS}; dL["all"] = sum(w[g] * dL[g] for g in GROUPS)
        P(f"--- path {key}: loss change " + "  ".join(f"{g} {dL[g]:+.3f} (attributed {am[g].sum():+.3f})" for g in ["all"] + GROUPS))
        P("    share of the attributed loss change by layer type (%):")
        P(f"    {'':8s}" + "".join(f"{t:>7s}" for t in TYPES))
        for g in ["all", "sub_neg", "mul"]: P(f"    {g:8s}" + "".join(f"{100 * am[g][TY == t].sum() / am[g].sum():7.1f}" for t in TYPES))
        P("    by layer (%), all questions: " + " ".join(f"{100 * am['all'][LY == l].sum() / am['all'].sum():.0f}" for l in range(24)))
        P("    by layer (%), sub_neg:       " + " ".join(f"{100 * am['sub_neg'][LY == l].sum() / am['sub_neg'].sum():.0f}" for l in range(24)))
        o = np.argsort(am["all"]); P("    top 8 modules (all): " + ", ".join(f"{names[i].replace('layers.', 'L').replace('self_attn.', '').replace('mlp.', '').replace('_proj', '')} {100 * am['all'][i] / am['all'].sum():.1f}%" for i in o[:8]))
        o = np.argsort(am["sub_neg"]); P("    top 8 modules (sub_neg): " + ", ".join(f"{names[i].replace('layers.', 'L').replace('self_attn.', '').replace('mlp.', '').replace('_proj', '')} {100 * am['sub_neg'][i] / am['sub_neg'].sum():.1f}%" for i in o[:8]))
        if "comp" in r:
            ac = sum(w[g] * np.array(r["comp"][g]) for g in GROUPS)
            P("    share of the attributed loss change in singular direction i of the difference, summed over modules (%): " +
              " ".join(f"i={i + 1}: {100 * ac[:, i].sum() / am['all'].sum():.1f}" for i in [0, 1, 2, 3]) + f" | first 8: {100 * ac[:, :8].sum() / am['all'].sum():.1f} | first 64: {100 * ac.sum() / am['all'].sum():.1f}")

def iso_tables():
    keys = [k for k in R if k.startswith("iso|")]
    if not keys: return
    P(); P("=" * 100); P("8. Causal check: G_lo plus only the selected pieces of (G_hi - G_lo)"); P("=" * 100)
    for lab in ["3>50", "3>6", "3>6|by=sub_neg"]:
        ks = [k for k in keys if k.split("|mod|")[0].split("|comp|")[0].split("|knock|")[0] == f"iso|{lab}"]
        if not ks: continue
        lo, hi = (int(x) for x in lab.split("|")[0].split(">"))
        P(f"--- {lab}:   G{lo} {A(f'G{lo}'):.1f} (sub- {A(f'G{lo}', 'sub_neg'):.1f})   G{hi} {A(f'G{hi}'):.1f} (sub- {A(f'G{hi}', 'sub_neg'):.1f})")
        P(f"    {'pieces added to G_lo':40s} {'all':>6s} {'sub-':>6s} {'mul':>6s} {'loss':>7s}  {'share of |diff|^2':>18s} {'share of attribution':>21s}")
        for k in ks:
            r = R[k]; P(f"    {k.replace(f'iso|{lab}|', ''):40s} {A(k):6.1f} {A(k, 'sub_neg'):6.1f} {A(k, 'mul'):6.1f} {N(k):7.3f}  {100 * r['energy']:17.1f}% {100 * r['attr']:20.1f}%")
iso_tables()
if os.path.exists(f"{IN}/extra.json"):
    ex = json.load(open(f"{IN}/extra.json"))
    P(); P("=" * 100); P('9. The minus sign as a number: first answer position, logit of "-" minus the largest digit logit (mean over questions)'); P("=" * 100)
    P(f"{'model':28s} {'answer < 0':>11s} {'sub, >= 0':>10s} {'other':>8s}   {'\"-\" wins on answer < 0':>24s}")
    names9 = {"par|3": "part of G3 along G50", "perp|3": "rest of G3"}
    for k, v in ex.items():
        lab = names9.get(k, k.replace("inc|", "only leg ").replace("line|", "line ").replace("dirsize|dir=3|size=", "direction of G3, size of G"))
        P(f"{lab:28s} {v['neg']:+11.1f} {v['sub_pos']:+10.1f} {v['other']:+8.1f}   {100 * v['neg_frac_minus_wins']:23.1f}%")
if os.path.exists(f"{IN}/raw.json"):
    rw = json.load(open(f"{IN}/raw.json"))
    P(); P("First token written on the 253 questions with a negative answer (count):")
    for k, v in rw.items():
        c = dict(v["first_token_on_negative"]); P(f"{k:6s} ' -' (space, minus): {c.get(' -', 0):3d}   '-': {c.get('-', 0):3d}   a digit or other: {253 - c.get(' -', 0) - c.get('-', 0):3d}")
    P("Examples (question | right answer | raw output of base | G3 | G6):")
    for j in range(8):
        q, a, _ = rw["base"]["examples"][j]
        P(f"  {q:24s} | {a:7d} | " + " | ".join(repr(rw[k]["examples"][j][2].split("<|im_end|>")[0]) for k in ["base", "G3", "G6"]))
open(f"{OUT}/summary.txt", "w").write("\n".join(lines) + "\n")
