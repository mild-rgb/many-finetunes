"""Text summary of a g_predict.py run. Usage: python summarize_gpredict.py DIR > DIR/summary.txt
Reads modestats_*.json, pstats_*.json, results.jsonl, energy.json, fit.json (as downloaded from gpredict/ on the HF repo)."""
import sys, json, os
import numpy as np
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import g_predict_fit as gf

D = sys.argv[1]
res = {}
if os.path.exists(f"{D}/results.jsonl"):
    for l in open(f"{D}/results.jsonl"):
        r = json.loads(l); res[r["key"]] = r
bits = lambda k: np.unpackbits(np.frombuffer(bytes.fromhex(res[k]["bits"]), dtype=np.uint8))[:res[k].get("n", 2000)].astype(bool)
GR = ["add", "sub_pos", "sub_neg", "mul", "div"]
def accline(k):
    if k not in res: return "   (not scored)"
    r = res[k]; return f"{100 * r['acc']:5.1f} | " + " ".join(f"{100 * r['acc_g'][g]:5.1f}" for g in GR) + f" | {r['nll']:.3f}"
tag6 = "3-6-12-25-50-200"; has200 = os.path.exists(f"{D}/modestats_{tag6}.json")
tag = tag6 if has200 else "3-6-12-25-50"
steps, names, K, C = gf.load(f"{D}/modestats_{tag}.json"); F = gf.Fit(steps, names, K, C)
ps = json.load(open(f"{D}/pstats_{tag}.json")); L = len(steps); GG = F.GG
en = json.load(open(f"{D}/energy.json")) if os.path.exists(f"{D}/energy.json") else {}

print("=== The measured G's (noise-corrected: every inner product is between an even-seed mean and an odd-seed mean)")
print("steps   LoRAs  |G| rel. to G50   mean |dW|^2 per LoRA   rho    cosine(mean, true G)   accuracy | add sub+ sub- mul div | loss")
i50 = steps.index(50)
for a, s in enumerate(steps):
    e = en.get(str(s)); N = e["N"] if e else 0; E = np.mean(e["e"]) if e else float("nan"); rho = (E - GG[a, a]) / GG[a, a]
    print(f"{s:5d} {N:6d} {np.sqrt(GG[a, a] / GG[i50, i50]):10.3f} {E:18.3f} {rho:12.1f} {1 / np.sqrt(1 + rho / N) if N else float('nan'):12.3f}            {accline(f'G{s}')}")
print(f"base                                                                                    {accline('base')}")
print("\ncosine between G's:")
print("       " + " ".join(f"{s:7d}" for s in steps))
for a, s in enumerate(steps): print(f"{s:6d} " + " ".join(f"{GG[a, b] / np.sqrt(GG[a, a] * GG[b, b]):7.4f}" for b in range(L)))
print("\nsize ratio per doubling |G_2s| / |G_s|: " + "  ".join(f"{steps[a]}->{steps[a + 1]}: {np.sqrt(GG[a + 1, a + 1] / GG[a, a]):.3f}" for a in range(L - 1)))
leg = lambda a: (GG[a + 1, a + 1] - 2 * GG[a, a + 1] + GG[a, a])
legdot = lambda a: (GG[a + 2, a + 1] - GG[a + 2, a] - GG[a + 1, a + 1] + GG[a + 1, a])
print("cosine between one step of the path and the next (step = G_next - G_prev): " + "  ".join(
    f"({steps[a]}->{steps[a + 1]}, {steps[a + 1]}->{steps[a + 2]}): {legdot(a) / np.sqrt(leg(a) * leg(a + 1)):.3f}" for a in range(L - 2)))
if "50" in en:
    e = np.array(en["50"]["e"]); pr = np.array(en["50"]["proj"]); N = len(e); loo = (N * pr - e) / (N - 1)
    print(f"\n50-step LoRAs trained on Colab (seeds 0-189) vs on a pod (190-199): |dW|^2 {e[:190].mean():.3f} +- {e[:190].std():.3f} vs {e[190:].mean():.3f} +- {e[190:].std():.3f}"
          f" | <dW, mean of the others> {loo[:190].mean():.4f} +- {loo[:190].std():.4f} vs {loo[190:].mean():.4f} +- {loo[190:].std():.4f}")
for s in steps:
    for q in ("half0", "half1"):
        if f"G{s}|{q}" in res: print(f"G{s} {q}: {accline(f'G{s}|{q}')}")
    sg = [res[k]["acc"] for k in res if k.startswith(f"G{s}|lora")]
    if sg: print(f"G{s} single LoRAs ({len(sg)}): mean accuracy {100 * np.mean(sg):.1f} (min {100 * min(sg):.1f}, max {100 * max(sg):.1f})")

def table(prefix, title, tgt):
    print(f"\n=== {title}")
    t = steps.index(tgt) if tgt in steps else None
    print("(noise: noise energy left in the predicted matrix / its signal energy; a plain mean of ~200 LoRAs has 0.23. Rows marked r16 keep the top")
    print(" 16 input-side directions per module; their cosine and skill are not shown because the even-odd estimate is biased for them.)")
    print(f"{'prediction':36s} " + ("cosine  skill   size  noise | " if t is not None else "size/G50 cos(G50) noise | ") + "accuracy | add sub+ sub- mul div | loss" + (" | same right/wrong as the real G" if t is not None else ""))
    for k, v in ps.items():
        if not k.startswith(prefix): continue
        pp = np.array(v["pp"]); nz = (sum(v["raw"]) - pp.sum()) / pp.sum()
        if t is not None:
            m = F.metrics(pp, np.array(v["pg"][str(tgt)]), t, steps.index(v["persist"]))
            agree = f" | {100 * (bits(k) == bits(f'G{tgt}')).mean():.1f}%" if k in res and f"G{tgt}" in res else ""
            if "r16" in k: print(f"{k:36s}      -      -      -      - | {accline(k)}{agree}")
            else: print(f"{k:36s} {m['cos']:.4f} {m['skill']:6.3f} {m['size']:6.3f} {nz:6.2f} | {accline(k)}{agree}")
        else:
            pg = np.array(v["pg"]["50"]).sum()
            print(f"{k:36s} {np.sqrt(pp.sum() / GG[i50, i50]):7.3f} {pg / np.sqrt(pp.sum() * GG[i50, i50]):8.4f} {nz:5.2f} | {accline(k)}")
    if t is not None: print(f"{'the real G' + str(tgt):36s} 1.0000  1.000  1.000 | {accline(f'G{tgt}')}")
table("50|", "G50 predicted from G3, G6, G12, G25 (one doubling ahead; skill is against 'G50 = G25')", 50)
table("h50|", "G50 predicted from G3, G6, G12 only (two doublings ahead, the same distance as 50 -> 200; skill is against 'G50 = G12')", 50)
table("100|", "Predicted G100 (not trained)", 100)
table("200|", "G200 predicted from G3 .. G50" + (" vs the trained G200 (skill is against 'G200 = G50')" if has200 else " (G200 not trained yet)"), 200)

print("\n=== Noise controls: a measured G plus lam x (even-seed mean - odd-seed mean) / 2, i.e. the same G with (1 + lam^2) times its noise")
print(f"{'model':36s} noise | accuracy | add sub+ sub- mul div | loss")
for k, v in ps.items():
    if k.startswith("noise|"): print(f"{k:36s} {(sum(v['raw']) - sum(v['pp'])) / sum(v['pp']):5.2f} | {accline(k)}")
print("\n=== Diagnostics that use the target itself: the newest earlier G plus only the part of the real step that the trend / the span of the earlier G's does not explain")
for k in ps:
    if k.startswith(("diag", "line200", "size200")): print(f"{k:36s} | {accline(k)}")
if "G200|r16" in res: print(f"\nG200 cut to rank 16 per module: {accline('G200|r16')}")
if has200:
    print("\n=== After the fact: the best any fixed combination of G3..G50 could have done for G200 (fitted on G200 itself)")
    i200 = steps.index(200)
    for m in range(1, i50 + 2):
        idx = list(range(i50 + 1 - m, i50 + 1)); w = np.linalg.solve(GG[np.ix_(idx, idx)], GG[idx, i200])
        pp = w @ GG[np.ix_(idx, idx)] @ w; pt = w @ GG[idx, i200]
        e0 = GG[i50, i50] - 2 * GG[i50, i200] + GG[i200, i200]
        print(f"  newest {m} G's: weights (oldest first) {np.round(w, 2).tolist()} cosine {pt / np.sqrt(pp * GG[i200, i200]):.4f} skill {1 - (pp - 2 * pt + GG[i200, i200]) / e0:.3f}")
    print("\nPer layer type: cosine(G50, G200), size ratio, and cosine of the primary prediction with G200")
    prim = [k for k in ps if k.startswith("200|") and json.load(open(f"{D}/fit.json"))["primary200"] == k]
    for ty in ["q", "k", "v", "o", "gate", "up", "down"]:
        ix = [i for i, n in enumerate(names) if gf.TYPE(n) == ty]; T = C[ix, 0, K].sum(0)
        s = f"  {ty:5s} cos(G50,G200) {T[i50, i200] / np.sqrt(T[i50, i50] * T[i200, i200]):.4f} size G200/G50 {np.sqrt(T[i200, i200] / T[i50, i50]):.3f}"
        for k in prim:
            pp = np.array(ps[k]["pp"])[ix].sum(); pt = np.array(ps[k]["pg"]["200"])[ix].sum()
            s += f" | prediction: cos {pt / np.sqrt(pp * T[i200, i200]):.4f} size {np.sqrt(pp / T[i200, i200]):.3f}"
        print(s)

# other question sets: python summarize_gpredict.py DIR NAME=DIR2 ... (DIR2 = gpredict/evalset_NAME downloaded from the HF repo)
SHOW = ["base"] + [f"G{s}" for s in steps]
def evalset(name, d):
    rs = {}
    for l in open(f"{d}/results.jsonl"):
        r = json.loads(l); rs[r["key"]] = r
    fit = json.load(open(f"{D}/fit.json")); prim = fit.get("primary200")
    cols = [k for k in SHOW if k in rs] + [k for k in rs if k.startswith("200|") and "r16" not in k and
            (k == prim or k in ("200|roll|persist", "200|decay-lin", "200|oracle2", "200|oracle5", "200|oracle-trend"))]
    cols = list(dict.fromkeys(cols)); short = lambda k: ("pred:" + k.split("|")[-1]) if k.startswith("200|") else k
    n = rs[cols[0]]["n"]; b = lambda k: np.unpackbits(np.frombuffer(bytes.fromhex(rs[k]["bits"]), dtype=np.uint8))[:n].astype(bool)
    print(f"\n=== Question set '{name}' ({n} questions): accuracy in %" + (f"; pred:{prim.split('|')[-1]} is the prediction chosen before G200 existed" if prim in rs else ""))
    print(f"{'':34s} " + " ".join(f"{short(k)[:12]:>12s}" for k in cols))
    print(f"{'all':34s} " + " ".join(f"{100 * rs[k]['acc']:12.1f}" for k in cols))
    print(f"{'loss (teacher forced)':34s} " + " ".join(f"{rs[k]['nll']:12.3f}" for k in cols))
    for fld, ttl in (("acc_g", "by operation"), ("acc_s", "by suite"), ("acc_l", "by level")):
        ks = list(rs[cols[0]].get(fld, {}))
        if not ks: continue
        print(f"-- {ttl}")
        for g in ks: print(f"{g[:34]:34s} " + " ".join(f"{100 * rs[k][fld].get(g, float('nan')):12.1f}" for k in cols))
    if prim in rs and "G200" in rs:
        for k in [c for c in cols if c.startswith("200|")]:
            x, y = b(k), b("G200")
            print(f"{short(k)} vs trained G200: same right/wrong on {100 * (x == y).mean():.1f}% of questions; only the prediction right {int((x & ~y).sum())}, only G200 right {int((~x & y).sum())}")
        if "G50" in rs:
            x, y = b("G50"), b("G200"); print(f"G50 vs trained G200: same on {100 * (x == y).mean():.1f}%; only G50 right {int((x & ~y).sum())}, only G200 right {int((~x & y).sum())}")
    for k in rs:
        if k.startswith("noise|G200") or k == "G200|r16" or k.startswith("G200|half"): print(f"{k:34s} {100 * rs[k]['acc']:.1f}  loss {rs[k]['nll']:.3f}")
for a in sys.argv[2:]:
    nm, d = a.split("=", 1)
    if os.path.exists(f"{d}/results.jsonl"): evalset(nm, d)
