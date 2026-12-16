"""Text tables from the sign_circuit.py result files.  python summarize_sign.py DIR > summary.txt
DIR holds beh.json, probe.json, patch_*.json, weights.json, shift.json, follow_*.json (any subset)."""
import glob, json, os, sys
import numpy as np

D = sys.argv[1] if len(sys.argv) > 1 else "runs/sign_circuit"
NH = 14
hn = lambda i: f"{i // NH}.{i % NH}"
J = lambda f: json.load(open(os.path.join(D, f)))
have = lambda f: os.path.exists(os.path.join(D, f))
row = lambda xs, fmt="5.2f": " ".join(format(x, fmt) for x in xs)


def auc(neg, pos):
    neg, pos = np.asarray(neg), np.asarray(pos); allv = np.concatenate([neg, pos]); r = allv.argsort().argsort() + 1
    return (r[:len(neg)].sum() - len(neg) * (len(neg) + 1) / 2) / (len(neg) * len(pos))


def merged(pattern):
    sets, posn = {}, None
    for f in sorted(glob.glob(os.path.join(D, pattern))):
        d = json.load(open(f)); posn = d.get("posn", posn)
        for k, v in d["sets"].items():
            if k not in sets or len(v) > len(sets[k]): sets[k] = v
    return sets, posn


def beh():
    d = J("beh.json"); rows = d["rows"]; MINUS = 12
    print("=" * 100 + "\n1. BEHAVIOUR.  LD = logit('-') - best digit logit at the answer position; '-' = share of prompts whose first token is '-'\n" + "=" * 100)
    print("val accuracy (2,000 questions):", {k: {a: round(b, 3) for a, b in v.items()} for k, v in d["val"].items()})
    g = lambda **kw: np.array([all(r[k] == v for k, v in kw.items()) for r in rows])
    neg = np.array([r["neg"] for r in rows]).astype(bool)
    print("\nall operand-length pairs (1-5 digits each), subtraction:")
    print(f"  {'model':16s} LD neg  LD pos    gap    AUC  '-' neg  '-' pos")
    for k, m in d["models"].items():
        L, A = np.array(m["ld"]), np.array(m["am"]); s = g(set="grid") & np.array([r["a"] != r["b"] for r in rows])
        print(f"  {k:16s} {L[s & neg].mean():6.1f}  {L[s & ~neg].mean():6.1f}  {L[s & neg].mean() - L[s & ~neg].mean():5.1f}  {auc(L[s & neg], L[s & ~neg]):5.3f}  {(A[s & neg] == MINUS).mean():7.2f}  {(A[s & ~neg] == MINUS).mean():7.2f}")
    print("\nsame-length operands by the first digit that differs (d digits | differs at digit k): '-' rate on negatives, AUC of LD")
    cats = sorted({r["cat"] for r in rows if r["set"] == "samek"})
    print(f"  {'model':8s}", " ".join(f"{c:>10s}" for c in cats))
    for k in ("base", "G3", "G6", "G12", "G50"):
        L, A = np.array(d["models"][k]["ld"]), np.array(d["models"][k]["am"]); out = []
        for c in cats:
            s = g(set="samek", cat=c); out.append(f"{(A[s & neg] == MINUS).mean():.2f}/{auc(L[s & neg], L[s & ~neg]):.2f}")
        print(f"  {k:8s}", " ".join(f"{o:>10s}" for o in out))
    print("\nother prompts, '-' rate (all should be 0 except negative subtraction in other templates):")
    for k in ("base", "G3", "G6", "G50"):
        A = np.array(d["models"][k]["am"]); L = np.array(d["models"][k]["ld"]); o = {}
        for c in ("+", "*"): o[c] = round(float((A[g(set="ops", cat=c)] == MINUS).mean()), 3)
        o["a==b"] = round(float((A[g(set="eq")] == MINUS).mean()), 3)
        t = g(set="tmpl"); o["templates neg"] = round(float((A[t & neg] == MINUS).mean()), 3); o["templates pos"] = round(float((A[t & ~neg] == MINUS).mean()), 3)
        o["LD on + (b>a / b<a)"] = (round(float(L[g(set="ops", cat="+") & neg].mean()), 1), round(float(L[g(set="ops", cat="+") & ~neg].mean()), 1))
        print(f"  {k:6s}", o)


def probe():
    d = J("probe.json"); P = d["pnames"]; il = P.index("LAST") if "LAST" in P else len(P) - 1
    print("\n" + "=" * 100 + "\n2. PROBES AND STEERING.  'a < b' read from the residual stream (held-out accuracy of a linear probe), 4,000 prompts\n" + "=" * 100)
    print("positions:", P)
    for key, r in d["models"].items():
        print(f"\n-- {key}: LD neg {r['ld_neg']} pos {r['ld_pos']}, '-' rate neg {r['rate_neg']} pos {r['rate_pos']}")
        a = np.array(r["acc_lda"]); s2a = np.array(r["sub2add_lda"])
        print("   probe accuracy by layer (0, 2, .. 22; layer 24 is after the final norm and left out)")
        for nm, arr in (("subtraction", a), ("probe trained on subtraction, tested on addition", s2a)):
            print(f"   {nm}")
            for p in range(len(P)):
                if arr[:, p].max() > 0.6: print(f"     {P[p]:10s}", row(arr[0:24:2, p]))
        print("   size of the class-mean difference at LAST / activation norm, layers 12-23:", row([x[il] for x in r["dm_norm"]][12:24]))
        print("   cosine of that difference with the '-' minus digits unembedding, layers 12-23:", row(r["cos_dm_unembed"][12:24]))
        print("   logit lens of the difference at LAST:", {l: r["lens_top"][l][:4] for l in (16, 20, 23)})
        for o in d["models"]:
            if f"cos_dm_vs_{o}" in r: print(f"   cosine with {o}'s direction at LAST, layers 12-23:", row([x[il] for x in r[f'cos_dm_vs_{o}']][12:24]))
        print("   MLP probe at LAST after erasing the linear direction (layer: linear before, MLP after erasing, linear after erasing):", {l: (v["full"], v["erased_mlp"], v["erased_lda"]) for l, v in r["mlp_probe"].items()})
        b = r["steer_base"]; gap = b[0] - b[1]
        print(f"   steering baseline: LD neg {b[0]} pos {b[1]}, '-' neg {b[2]} pos {b[3]}")
        for mode in ("add", "erase"):
            print(f"   {mode} the direction at one (layer, position): share of the LD gap moved, negatives pushed to positive | positives pushed to negative")
            print("        ", " ".join(f"{p[:5]:>5s}" for p in P), "|", " ".join(f"{p[:5]:>5s}" for p in P))
            for l in sorted(r[mode], key=int):
                if int(l) >= 24: continue
                v = np.array(r[mode][l]); print(f"     L{int(l):2d}", row((b[0] - v[:, 0]) / gap), "|", row((v[:, 1] - b[1]) / gap))
            print(f"   {mode} at LAST, '-' rate on negatives / positives by layer:", {int(l): (r[mode][l][il][2], r[mode][l][il][3]) for l in sorted(r[mode], key=int) if int(l) < 24})
        print("   random direction of the same size at LAST [LD neg, LD pos, '-' neg, '-' pos]:", {int(l): r["add_rand"][l] for l in sorted(r["add_rand"], key=int) if int(l) in (8, 14, 16, 20)})


def patch():
    S, POS = merged("patch_*.json")
    print("\n" + "=" * 100 + "\n3. ACTIVATION PATCHING on aligned prompt pairs (same positions, opposite sign).  Effects are shares of the LD gap.\n   to_neg = the negative run's activation put into the positive run; to_pos = the reverse.\n" + "=" * 100)
    for sn in ("DIGb", "DIGa", "LEN"):
        if sn not in S: continue
        print(f"\n#### set {sn}, example pair {S[sn]['example']}")
        for key in ("base", "G3", "G6"):
            if key not in S[sn]: continue
            r = S[sn][key]; H = np.array(r["head"])
            print(f"\n== {sn} / {key}: LD neg {r['ld_neg']} pos {r['ld_pos']} gap {r['gap']}, '-' rate neg {r['rate_neg']} pos {r['rate_pos']}")
            print("   residual patch (to_neg) at one (layer, position); columns:", [POS[p] for p in r["resid_pos"]])
            for l in sorted(r["resid"], key=int):
                if int(l) < 24: print(f"     L{int(l):2d}", row(r["resid"][l]))
            for ci, cn in enumerate(r["head_cols"]):
                o = np.argsort(-H[:, :, ci].flatten())[:10]; print(f"   heads, {cn:14s}:", " ".join(f"{hn(i)}:{H[i // NH, i % NH, ci]:.2f}" for i in o), "| sum of all", round(float(H[:, :, ci].sum()), 2))
            A, M = np.array(r["attn_layer"]), np.array(r["mlp_layer"])
            for ci, cn in enumerate(r["layer_cols"]):
                print(f"   attention layer, {cn:14s}", row(A[:, ci])); print(f"   MLP layer,       {cn:14s}", row(M[:, ci]))
            print("   top-k heads patched together (ranked by single effect):")
            for k, v in r["topk"].items(): print(f"     k={k:>3}: to_neg {v['to_neg']:.2f} (sum of singles {v['sum_to_neg']:.2f}), to_pos {v['to_pos']:.2f} (sum {v['sum_to_pos']:.2f}), '-' on negatives after knock-out {v['rate_neg_after_knockout']} | all the other heads together: to_neg {v['rest_to_neg']:.2f}, to_pos {v['rest_to_pos']:.2f}")
            print("     random k heads:", r["randk"]); print("     ranking:", " ".join(hn(i) for i in r["rank"][:24]))
            for K in (8, 32):
                if f"to_pos_after_top{K}" in r:
                    E = np.array(r[f"to_pos_after_top{K}"]["head"]); o = np.argsort(-E.flatten())[:6]
                    print(f"   backup check: after knocking out the top {K} (LD {r[f'to_pos_after_top{K}']['ld_after_knockout']}), the heads that now matter most:", " ".join(f"{hn(i)}:{E[i // NH, i % NH]:.2f} (before {H[i // NH, i % NH, 1]:.2f})" for i in o), "| sum over all others", round(float(E.sum()), 2))
            print("   MLPs patched together, ranking", r["mlp_rank"][:8], {k: (v["to_neg"], v["to_pos"]) for k, v in r["mlp_topk"].items()})
            print("   attention knock-outs between position groups", r["knock_cols"])
            for k, v in r["knock"].items(): print(f"     {k:40s}", v)
            an = np.array(r["attn_last"]["neg"]); o = np.argsort(-H[:, :, 3].flatten())[:8]
            print("   attention from LAST of the top heads (last-position ranking), to positions 6..23:")
            for i in o: print(f"     {hn(i):>5s} effect {H[i // NH, i % NH, 3]:.2f}:", row(an[i // NH, i % NH, 6:], ".2f"))


def weights():
    d = J("weights.json"); c = d["cfg"]
    print("\n" + "=" * 100 + "\n4. WEIGHT TESTS with D = G6 - G3 on 1,000 mixed prompts.  [LD neg, LD pos, '-' rate neg, '-' rate pos]\n" + "=" * 100)
    f = lambda k: f"LD {c[k]['ld_neg']:6.1f} /{c[k]['ld_pos']:6.1f}  '-' {c[k]['rate_neg']:.2f} / {c[k]['rate_pos']:.2f}"
    for k in ("base", "G3", "G6", "G50"): print(f"  {k:26s}", f(k))
    names = ["type:" + t for t in ("q", "k", "v", "o", "gate", "up", "down")] + ["attn", "mlp"] + [f"layers:{a}-{a + 5}" for a in (0, 6, 12, 18)] + [f"mlp:{a}-{a + 5}" for a in (0, 6, 12, 18)] + [f"attn:{a}-{a + 5}" for a in (0, 6, 12, 18)] + [f"lt:{L}" for L in (4, 8, 12, 16, 20)] + [f"ge:{L}" for L in (4, 8, 12, 16, 20)] + ["even", "odd"] + [f"half{s}{x}" for s in range(5) for x in "ab"] + [f"quarter{s}_{i}" for s in range(2) for i in range(4)]
    print("\n  part of D              G3 + part                        | G6 - part                        | G3 + 2 x part")
    for n in names:
        a, b, e = f"G3+D[{n}]", f"G6-D[{n}]", f"G3+2*D[{n}]"
        if a in c: print(f"  {n:16s} {f(a)} | {f(b)} | {f(e) if e in c else ''}")
    P = lambda lab, key, fld, fmt="5.1f": print(f"  {lab:38s}", " ".join(format(c[key.format(l=l)][fld], fmt) for l in range(24)))
    print("\n  single layers 0..23")
    P("G3 + D[layer]: LD neg", "G3+D[layer:{l}]", "ld_neg"); P("G3 + D[layer]: LD pos", "G3+D[layer:{l}]", "ld_pos"); P("G3 + D[layer MLP only]: LD neg", "G3+D[layer_mlp:{l}]", "ld_neg"); P("G3 + D[layer attention only]: LD neg", "G3+D[layer_attn:{l}]", "ld_neg")
    P("G6 - D[layer]: LD neg", "G6-D[layer:{l}]", "ld_neg"); P("G6 - D[layer]: '-' on negatives", "G6-D[layer:{l}]", "rate_neg", "5.2f")
    print("\n  dose and rank")
    for k in c:
        if (k.startswith("G3+") and k.endswith("*D")) or "rank" in k: print(f"  {k:26s}", f(k))
    if "modules" in d:
        m = d["modules"]
        print("\n  top singular direction of D per module, output side: write ratio toward '-' minus digits, by layer")
        for t, nm in (("down_proj", "mlp.down_proj"), ("o_proj", "self_attn.o_proj")):
            print(f"  {t:10s} write ratio:", row([m[f"layers.{l}.{nm}"]["write_ratio"] for l in range(24)], "4.1f")); print(f"  {t:10s} cos with '-' :", row([m[f"layers.{l}.{nm}"]["cos_u1_minus"] for l in range(24)]))
        for l in (19, 20, 21, 22, 23): print(f"  down_proj layer {l} reads out as", m[f"layers.{l}.mlp.down_proj"]["u1_tokens"][:5], "/ other sign", m[f"layers.{l}.mlp.down_proj"]["u1_tokens_other_sign"][:5])
    if "posmask" in d:
        print("\n  D applied only at some token positions (forward hooks), aligned sets", d.get("cols"))
        for sn, o in d["posmask"].items():
            print(f"  set {sn}")
            for k, v in o.items():
                if "plain" in k or "| all" in k or "layers all" in k: print(f"     {k:58s}", v)


def shift():
    d = J("shift.json"); ref = d["ref"]
    print("\n" + "=" * 100 + "\n5. FIXED-VECTOR TEST at the answer position.  v[layer] = mean over prompts of (residual of model B - residual of model A) at LAST,\n   fitted on one half of 1,000 mixed prompts, tested on the other half.  Cells: LD neg / LD pos / '-' rate neg / '-' rate pos\n" + "=" * 100)
    f = lambda m: f"{m['ld_neg']:.1f}/{m['ld_pos']:.1f}/{m['rate_neg']:.2f}/{m['rate_pos']:.2f}"
    print("reference:", {k: f(v) for k, v in ref.items()})
    for pr, r in d["pairs"].items():
        sel = [l for l in sorted(r["add_fixed"], key=int) if int(l) in (2, 6, 10, 12, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23)]
        print(f"\n== {pr}"); print(f"   {'layer':42s}", " ".join(f"{int(l):>5d}" for l in sel))
        for nm, lab in (("rel_norm", "size / residual norm"), ("fixed_share", "share of the difference that is the same for all prompts"), ("cos_neg_pos", "cosine of the mean difference on neg vs pos prompts"), ("cos_sign_dir", "cosine with the sign direction"), ("cos_minus_unembed", "cosine with the '-' unembedding")):
            print(f"   {lab[:42]:42s}", row([r[nm][int(l)] for l in sel]))
        for nm, lab in (("add_fixed", "A + fixed vector"), ("transplant_last", "A + each prompt's own difference"), ("add_random", "A + random vector, same size"), ("remove_fixed", "B - fixed vector")):
            for fld in ("ld_neg", "ld_pos", "rate_neg", "rate_pos"): print(f"   {lab + ': ' + fld:42s}", row([r[nm][l][fld] for l in sel], "5.1f" if "ld" in fld else "5.2f"))
        print("   dose (layer: multiple of the fixed vector):", {i: {s: f(m) for s, m in v.items()} for i, v in r["dose"].items()})
        print("   A + sign direction at the same size:", {i: f(m) for i, m in r["add_sign_dir"].items()})
        print("   logit lens of the fixed vector:", {i: r["lens_top"][i][:5] for i in (15, 20, 23)})


def follow():
    S, POS = merged("follow*.json")
    print("\n" + "=" * 100 + "\n6. FOLLOW-UP: logit attribution with the true final residual, read-out curve, the copy step, how the comparison is built\n" + "=" * 100)
    for sn in ("DIGb", "LEN"):
        if sn not in S: continue
        print(f"\n#### set {sn}, example {S[sn]['example']}")
        for key in ("base", "G3", "G6"):
            r = S[sn].get(key)
            if not r or "dla" not in r: continue
            print(f"\n== {sn} / {key}: LD neg {r['ld_neg']} pos {r['ld_pos']} gap {r['gap']}")
            dl = r["dla"]
            print(f"   logits (neg prompts | pos prompts): '-' {dl['neg']['true']['minus']} | {dl['pos']['true']['minus']}; best digit {dl['neg']['true']['topdig']} | {dl['pos']['true']['topdig']}; sum of parts for '-' on neg {dl['neg']['check']}")
            for dn, lab in (("minus", "direct effect on the '-' logit"), ("topdig", "direct effect on the best digit's logit")):
                for comp in ("attn", "mlp"):
                    print(f"   {lab}, {comp:4s} layers 12-23, neg:", row([dl["neg"][dn][f"{comp}{l}"] for l in range(12, 24)], "6.1f"), "| pos:", row([dl["pos"][dn][f"{comp}{l}"] for l in range(12, 24)], "6.1f"))
                print(f"   {lab}, embedding + layers 0-11: neg {sum(dl['neg'][dn][f'{c}{l}'] for c in ('attn', 'mlp') for l in range(12)) + dl['neg'][dn]['emb']:.1f} pos {sum(dl['pos'][dn][f'{c}{l}'] for c in ('attn', 'mlp') for l in range(12)) + dl['pos'][dn]['emb']:.1f}")
            hm = {l: np.array(v) for l, v in dl["neg"]["heads_minus"].items()}; hp = {l: np.array(v) for l, v in dl["pos"]["heads_minus"].items()}
            flat = sorted(((hm[l][h] - hp[l][h], l, h) for l in hm for h in range(NH)), key=lambda t: -abs(t[0]))[:8]
            print("   heads with the largest neg - pos difference in direct '-' effect:", " ".join(f"{l}.{h}:{x:+.1f}" for x, l, h in flat))
            print("   read-out curve: positive prompts moved s x (sign direction) at LAST after layer 14  [LD, '-' logit, best digit logit, '-' rate, ' -' logit]")
            for s_, v in r["dose"].items(): print(f"     s={float(s_):5.2f}", v)
            print("   copy step, heads patched at LAST only [to_neg, to_pos, '-' rate on negatives after knock-out]")
            for k, v in r["mover"].items(): print(f"     {k:30s}", v)
            print("   attention knock-outs [LD neg, LD pos, '-' neg, '-' pos]")
            for k, v in r["knock"].items():
                if k.startswith("LAST"): print(f"     {k:46s}", v)
        if "transplant" in S[sn]:
            print(f"\n   {sn}: lower layers of one model under the upper layers of another [LD neg, LD pos, '-' neg, '-' pos]")
            for k, v in S[sn]["transplant"].items(): print(f"     {k:44s}", v)
    print("\n-- how the comparison is built at b's digits (sets that differ in one digit of b; DIGk = operands share the first k-1 digits)")
    for sn in ("DIGb", "DIGk1", "DIGk2", "DIGk3", "DIGk4"):
        if sn not in S: continue
        print(f"\n#### set {sn}, example {S[sn]['example']}")
        for key in ("base", "G3", "G6"):
            r = S[sn].get(key)
            if not r or "head" not in r: continue
            H = np.array(r["head"]); print(f"== {sn} / {key}: LD neg {r['ld_neg']} pos {r['ld_pos']} gap {r['gap']}")
            for ci in (2, 3):
                o = np.argsort(-H[:, :, ci].flatten())[:9]; print(f"   heads, {r['head_cols'][ci]:18s}:", " ".join(f"{hn(i)}:{H[i // NH, i % NH, ci]:.2f}" for i in o))
            print("   residual patch (to_neg); columns b1 b2 b3 b4 | largest of the template positions | LAST")
            for l in sorted(r["resid"], key=int):
                v = r["resid"][l]; print(f"     L{int(l):2d}", row(v[:4]), "|", f"{max(v[4:12]):5.2f}", "|", f"{v[12]:5.2f}")
            print("   attention of the top heads from b1..b4 (rows, separated by /) to a1 a2 a3 a4 op b1 b2 b3 b4")
            for i in r["top_b_heads"][:8]:
                a = np.array(r["attn_from_b"][str(i)]["neg"]); print(f"     {hn(i):>5s}:", " / ".join(row(x, ".2f") for x in a))
            print("   attention knock-outs [LD neg, LD pos, '-' neg, '-' pos]")
            for k, v in r["knock"].items():
                if not k.startswith("LAST"): print(f"     {k:30s}", v)


for name, fn in (("beh.json", beh), ("probe.json", probe), ("patch_dig.json", patch), ("weights.json", weights), ("shift.json", shift), ("follow_digk.json", follow)):
    if have(name): fn()
