"""Summarise comparator_scan.py outputs: python summarize.py DIR [tag ...]  (DIR/<tag>/*.json). Writes DIR/summary.txt and DIR/summary.json."""
import sys, json, os
import numpy as np

DIR = sys.argv[1]; TAGS = sys.argv[2:] or sorted(t for t in os.listdir(DIR) if os.path.isdir(f"{DIR}/{t}"))
out = []; SUM = {}
def P(*a): s = " ".join(str(x) for x in a); print(s); out.append(s)
def J(tag, name):
    p = f"{DIR}/{tag}/{name}.json"; return json.load(open(p)) if os.path.exists(p) else None
f2 = lambda v: "  nan" if v is None else f"{v:5.2f}"
row = lambda xs: " ".join(f2(x) for x in xs)
def rank(a): r = np.empty(len(a)); r[np.argsort(a)] = np.arange(len(a)); return r
def spearman(a, b): a, b = np.array(a, float), np.array(b, float); return float(np.corrcoef(rank(a), rank(b))[0, 1])
def auc_of(score, lab):
    score, lab = np.array(score, float), np.array(lab, bool)
    if lab.sum() == 0 or (~lab).sum() == 0: return None
    r = rank(score) + 1; n1 = lab.sum(); return float((r[lab].sum() - n1 * (n1 + 1) / 2) / (n1 * (~lab).sum()))
def topk(M, k=6): fl = sorted(((M[l][h], f"{l}.{h}") for l in range(len(M)) for h in range(len(M[0])) if M[l][h] is not None), reverse=True)[:k]; return fl

for tag in TAGS:
    beh, cal, loc, comp, wts, sig, tp, tr = [J(tag, n) for n in ("beh", "cal", "locate", "comp", "weights", "sig", "transplant", "transfer")]
    if not cal: continue
    S = SUM[tag] = dict(model=cal["model"]); NL = len(cal["auc_b_last"]) - 1; S["layers"] = NL
    P("=" * 110); P(f"{tag}: {cal['model']}   ({NL} layers; operands of {cal['D']} digits; one digit per token: {cal['dpt']}; prefill {cal['pf']!r})")
    if beh:
        P("\nBEHAVIOUR  LD AUC / '-' written on negatives, by operand length 2..8")
        for pf in ("sp", "nosp"):
            P(f"  prefill {pf:4s} AUC", row([beh["res"][f"{pf}|{D}"]["auc"] for D in range(2, 9)]), "  '-' on neg", row([beh["res"][f"{pf}|{D}"]["minus_on_neg"] for D in range(2, 9)]))
        S["beh_auc"] = {D: beh["res"][f"{cal['pf']}|{D}"]["auc"] for D in range(2, 9)}; S["minus_on_neg"] = {D: beh["res"][f"{cal['pf']}|{D}"]["minus_on_neg"] for D in range(2, 9)}
    b = cal["beh"]; P(f"\nCALIBRATION SET  LD neg {b['ld_neg']:.1f}  pos {b['ld_pos']:.1f}  gap {b['gap']:.1f}  AUC {b['auc']:.2f}  '-' on neg {b['minus_on_neg']:.2f}  on pos {b['minus_on_pos']:.2f}")
    S["cal"] = b
    P("  held-out AUC of the verdict direction, by layer (0 = embeddings)")
    P("    Y's last token ", row(cal["auc_b_last"])); P("    answer position", row(cal["auc_ans"]))
    S["auc_b_last"] = cal["auc_b_last"]; S["auc_ans"] = cal["auc_ans"]
    if "cell_fit" in cal:
        cf = cal["cell_fit"]; P("  deciding digit: share of the cell-mean variance, by layer"); P("    token identity ", row(cf["r2_tokens"])); P("    step (unique)  ", row(cf["step_unique"])); P("    clock (unique) ", row(cf["clock_unique"]))
        P("    AUC of the step direction inside one token value", row(np.nanmean(np.array(cal["auc_step_within_token"], float), 0)))
        S["step_unique"] = cf["step_unique"]; S["clock_unique"] = cf["clock_unique"]
    if loc:
        r = loc["res"]; s = loc["summary"]; P("\nLOCATE  share of the LD gap moved by copying the residual stream from the partner prompt, by block")
        for g in ("a_op", "b", "b_notlast", "b_last", "mid", "last", "b_last_dir", "last_dir"): P(f"    {g:11s}", row(r[g]))
        P(f"  compare block {s.get('compare_layer')}  collect block {s['collect_layer']} (peak {s['collect_peak']:.2f})  copy block {s['copy_layer']}   of {NL}")
        S["locate"] = dict(s, b_last_dir_peak=max(r["b_last_dir"]), last_dir_at_copy=r["last_dir"][s["copy_layer"]] if s["copy_layer"] is not None else None,
                           b_last_at_peak=max(r["b_last"]), rel=[None if s.get(k) is None else round(s[k] / NL, 2) for k in ("compare_layer", "collect_layer", "copy_layer")])
        S["locate_curves"] = {g: r[g] for g in ("a_op", "b", "b_last", "last", "b_last_dir", "last_dir")}
    if comp:
        P("\nCOMPONENTS  share of the gap moved by one head's output / one MLP's output (copied from the partner at a group of positions)")
        S["comp"] = {}
        for g in comp["res"]["head"]:
            th = topk(comp["res"]["head"][g]); tm = sorted(((v, l) for l, v in enumerate(comp["res"]["mlp"][g])), reverse=True)[:5]; ta = sorted(((v, l) for l, v in enumerate(comp["res"]["attn"][g])), reverse=True)[:4]
            P(f"  at {g:7s} heads", " ".join(f"{n}:{v:.2f}" for v, n in th), "| MLPs", " ".join(f"{l}:{v:.2f}" for v, l in tm), "| attn layers", " ".join(f"{l}:{v:.2f}" for v, l in ta))
            S["comp"][g] = dict(heads=[(n, round(v, 3)) for v, n in th], mlps=[(l, round(v, 3)) for v, l in tm], attn=[(l, round(v, 3)) for v, l in ta])
    if wts and comp:
        w = wts["res"]; P("\nWEIGHTS  V x W scores against the patching results")
        S["weights"] = {}
        for sc, g, what in (("copy_z", "last", "copy (Y's last token -> answer position)"), ("copy_raw", "last", "copy, scaled by the verdict's size at the answer"), ("collect_z", "b_last", "collect (deciding digit -> Y's last token)"),
                            ("collect_z", "b", "collect, against patching at all of Y"), ("carry_b_z", "b", "carry (verdict direction at Y -> itself)")):
            if g not in comp["res"]["head"]: continue
            W = np.array(w[sc], float); Pm = np.array(comp["res"]["head"][g], float); imp = Pm.ravel() > max(0.05, 0.25 * Pm.max())
            tw = topk(w[sc], 8); tpm = topk(comp["res"]["head"][g], 5); rk = (-W.ravel()).argsort().argsort()
            ranks = [int(rk[int(n.split(".")[0]) * W.shape[1] + int(n.split(".")[1])]) + 1 for v, n in tpm]
            a = auc_of(W.ravel(), imp); sp = spearman(W.ravel(), Pm.ravel())
            P(f"  {what}"); P(f"     top by weights: {' '.join(f'{n}:{v:.1f}' for v, n in tw)}")
            P(f"     top by patching: {' '.join(f'{n}:{v:.2f}' for v, n in tpm)}   their weight rank among {W.size} heads: {ranks}")
            P(f"     AUC of the weight score for picking the {int(imp.sum())} heads that matter: {f2(a)}   Spearman over all heads: {sp:.2f}")
            S["weights"][f"{sc}|{g}"] = dict(top_weights=[(n, round(v, 2)) for v, n in tw], top_patch=[(n, round(v, 3)) for v, n in tpm], weight_rank_of_top_patch=ranks, auc=a, spearman=sp, n_heads=int(W.size))
        for sc, g, what in (("mlp_write_vb", "b", "MLP writes along the verdict at Y"), ("mlp_write_s", "b", "MLP writes along the step"), ("mlp_write_vans", "last", "MLP writes along the verdict at the answer"), ("mlp_write_minus", "last", "MLP writes along the '-' logit direction")):
            if g not in comp["res"]["mlp"]: continue
            sp = spearman(w[sc], comp["res"]["mlp"][g]); P(f"  {what:44s} (1 = random) {row(w[sc])}"); P(f"     Spearman with MLP patching at {g}: {sp:.2f}"); S["weights"][f"{sc}|{g}"] = dict(spearman=sp, values=w[sc])
        P("  cos(verdict at answer, '-' logit direction) by layer", row(w["cos_vans_minus"]))
    if sig:
        P("\nSIGNATURES")
        S["sig"] = {}
        if "top" in sig:
            for n, v in sig["top"].items(): P(f"  attention {n:8s} (min over lengths {sig.get('attention_lengths')}):", " ".join(f"{a}:{b:.2f}" for b, a in v[:6]))
            S["sig"]["attention"] = {n: [(a, round(b, 2)) for b, a in v[:5]] for n, v in sig["top"].items()}
        if "ablate_gap_left" in sig:
            for k, v in sig["ablate_gap_left"].items(): P(f"  gap left after removing {k:6s} at the deciding digit, places 1..{len(v)}:", row(v))
            S["sig"]["ablate"] = sig["ablate_gap_left"]
        if "gating" in sig:
            g = sig["gating"]; P(f"  LD ~ sign x deciding place R2 {g['r2_sign_x_place']:.3f} | LD ~ sum of local comparisons R2 {g['r2_sum_of_local']:.3f} | later places' coefficients {row(g['coef_later_places'])} vs deciding {row(g['coef_deciding'])}")
            S["sig"]["gating"] = g
    if wts and sig and "attention" in sig:
        A = sig["attention"]; w = wts["res"]; NHh = len(w["copy_z"][0])
        cz = np.clip(np.array(w["copy_z"], float), 0, None) * np.array(A["bus"], float)
        kz = np.clip(np.array(w["collect_z"], float), 0, None) * np.clip(np.array(A["collect"], float) - np.array(A["collect_other"], float), 0, None)
        pl = np.array(A["same"], float) + np.array(A["next"], float) - np.array(A["other"], float)
        P("\nQUICK SCORES (no patching): weight score x attention")
        S["quick"] = {}
        for nm, M, g in (("bus head     = copy score x attention(answer -> Y's last token)", cz, "last"), ("collect head = collect score x attention(Y's last -> deciding digit)", kz, "b_last"), ("place head   = attention(Y digit j -> X digit j or the token after it)", pl, "b")):
            t = topk(M.tolist(), 5); line = f"  {nm}: " + " ".join(f"{n}:{v:.2f}" for v, n in t); key = nm.split("=")[0].strip()
            S["quick"][key] = dict(top=[(n, round(v, 2)) for v, n in t])
            if comp and g in comp["res"]["head"]:
                tpm = topk(comp["res"]["head"][g], 3); rk = (-M.ravel()).argsort().argsort(); ranks = [int(rk[int(x.split(".")[0]) * NHh + int(x.split(".")[1])]) + 1 for v, x in tpm]
                line += f"   | patch top-3 at {g}: {' '.join(f'{x}:{v:.2f}' for v, x in tpm)}, their rank here {ranks}"; S["quick"][key].update(patch_top=[(x, round(v, 3)) for v, x in tpm], ranks=ranks)
            P(line)
    if tp:
        P(f"\nTRANSPLANT  push along the verdict direction at Y's last token, output of block {tp['layer_output']}; teacher-forced digit accuracy (neg answers / pos answers)")
        S["transplant"] = {}
        for D, res in tp["res"].items():
            P(f"  {D} digits: " + "  ".join(f"{n} {res[n + '|neg']['digit_acc']:.2f}/{res[n + '|pos']['digit_acc']:.2f}" for n in ("none", "push_neg_x1", "push_neg_x2", "push_pos_x1", "push_pos_x2", "random_x2")))
            P(f"            sign token: " + "  ".join(f"{n} {res[n + '|neg']['sign_acc']:.2f}" for n in ("none", "push_neg_x2", "push_pos_x2")))
            S["transplant"][D] = {n: [res[n + "|neg"]["digit_acc"], res[n + "|pos"]["digit_acc"], res[n + "|neg"]["sign_acc"]] for n in ("none", "push_neg_x1", "push_neg_x2", "push_pos_x1", "push_pos_x2", "random_x2")}
    if tr and tr.get("same_vocab"):
        P(f"\nTRANSFER  verdict directions carried from {tr['ref']} through a map fitted on token embeddings only")
        P("  own direction      AUC at Y's last", row(tr["auc_own"]["b"])); P("                     AUC at answer  ", row(tr["auc_own"]["ans"]))
        S["transfer"] = dict(own_b=tr["auc_own"]["b"], own_ans=tr["auc_own"]["ans"], own_swap=tr.get("own_swap_b_last_dir"), maps={})
        if tr.get("own_swap_b_last_dir"): P("                     swap at Y's last", row(tr["own_swap_b_last_dir"]))
        for n, m in tr["maps"].items():
            P(f"  {n:18s} AUC at Y's last", row(m["b"]["auc_mapped"])); P(f"  {'':18s} best ref layer ", row(m["b"]["auc_best"])); P(f"  {'':18s} cos with own   ", row(m["b"]["cos_mapped"]))
            P(f"  {'':18s} AUC at answer  ", row(m["ans"]["auc_mapped"])); P(f"  {'':18s} swap at Y's last", row(m["swap_b_last_dir"]))
            if comp and "heads_fixed" in m:
                for kind in ("heads_fixed", "heads_mapped"):
                    for sc, g in (("copy_z", "last"), ("collect_z", "b_last")):
                        W = np.array(m[kind][sc], float); tpm = topk(comp["res"]["head"][g], 3); rk = (-W.ravel()).argsort().argsort()
                        ranks = [int(rk[int(x.split(".")[0]) * W.shape[1] + int(x.split(".")[1])]) + 1 for v, x in tpm]
                        P(f"  {'':18s} {kind} {sc}: top {' '.join(f'{x}:{v:.1f}' for v, x in topk(m[kind][sc], 6))} | rank of patch top-3 ({' '.join(x for v, x in tpm)}): {ranks}")
                        S["transfer"].setdefault("heads", {})[f"{n}|{kind}|{sc}"] = dict(top=[(x, round(v, 1)) for v, x in topk(m[kind][sc], 6)], patch_top=[x for v, x in tpm], ranks=ranks)
            S["transfer"]["maps"][n] = dict(b=m["b"]["auc_mapped"], b_best=m["b"]["auc_best"], cos_b=m["b"]["cos_mapped"], ans=m["ans"]["auc_mapped"], ans_best=m["ans"]["auc_best"], cos_ans=m["ans"]["cos_mapped"], swap=m["swap_b_last_dir"])
    P("")
open(f"{DIR}/summary.txt", "w").write("\n".join(out)); json.dump(SUM, open(f"{DIR}/summary.json", "w"))
