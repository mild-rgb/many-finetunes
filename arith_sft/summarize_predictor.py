"""Text summary of the predictor run from the JSON files in runs/predictor (fit.json, matrix.json, patch_results.jsonl,
dose_fit.json, readout.json, labels.jsonl).  Usage: python summarize_predictor.py [DIR] > DIR/summary.txt"""
import sys, json, os
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else "runs/predictor"
J = lambda f: json.load(open(f"{D}/{f}")) if os.path.exists(f"{D}/{f}") else None
fit = J("fit.json") or {}; idx = J("index.json"); names = idx["names"]; steps = np.array([s for s, k in idx["index"]])
STEPS = [3, 6, 12, 25, 50]; TY = ["q", "k", "v", "o", "gate", "up", "down"]
mtype = np.array([n.split(".")[-1].replace("_proj", "") for n in names]); mlayer = np.array([int(n.split(".")[1]) for n in names])
P = print
pc = lambda x: f"{100 * x + 1e-9:5.1f}"                                         # halves round up (0.7825 -> 78.3)

if "A" in fit:
    A = fit["A"]
    P("1. Reading the step count (3 / 6 / 12 / 25 / 50, five classes) from one LoRA's weights. Held-out seeds, 1,274 LoRAs.")
    P("   'argmax' = five one-vs-rest ridge outputs, take the largest. 'regress' = predict log2(steps), take the nearest class.")
    P("   Chance is 27.5% (always answer '3 steps').\n")
    P("   feature (all 168 modules)                               argmax  regress   R^2 of log2(steps)")
    rows = [("size_total", "total size |dW| (one number)"), ("size", "size of each module (168 numbers)"), ("size_pattern", "module sizes relative to the total"),
            ("spec", "spectrum shape: 16 singular-value shares per module"), ("lin", "direction of dW, linear (ridge)"),
            ("out", "output side dW dW^T, size removed"), ("in", "input side dW^T dW, size removed"), ("a", "A matrices alone (A^T A)")]
    for k, lab in rows:
        if k in A: P(f"   {lab:55s} {pc(A[k]['acc'])}%  {pc(A[k]['acc_reg'])}%   {A[k]['r2_log2steps']:.4f}")
    if "lin_nearest_mean" in A: P(f"   {'direction of dW, nearest of the five G directions':55s} {pc(A['lin_nearest_mean']['acc'])}%")
    P("\n   confusion matrices (rows = true 3/6/12/25/50, columns = predicted), argmax:")
    for k in ("lin", "out", "in", "a"):
        if k in A: P(f"   {k:4s}", A[k]["conf"])
    P("\n   One module type at a time (24 modules), argmax accuracy %:")
    P("   feature    " + "".join(f"{t:>7s}" for t in TY))
    for k in ("lin", "out", "in", "a", "spec"):
        if k + "_type" in A: P(f"   {k:8s}   " + "".join(f"{100 * A[k + '_type'][t]['acc']:7.1f}" for t in TY))
    P("\n   ONE module alone, argmax accuracy %, mean over the 24 layers by type, then mean over types by layer group:")
    P("   feature    " + "".join(f"{t:>7s}" for t in TY) + "   | layers 0-5   6-11  12-17  18-23 |   min    max")
    for k in ("lin", "out", "in", "a", "spec"):
        if k + "_module" not in A: continue
        v = np.array([x["acc"] if isinstance(x, dict) else x for x in A[k + "_module"]]); m = v.reshape(24, 7)
        P(f"   {k:8s}   " + "".join(f"{100 * m[:, j].mean():7.1f}" for j in range(7)) + "   |      " + " ".join(f"{100 * m[a:a + 6].mean():6.1f}" for a in (0, 6, 12, 18))
          + f" | {100 * v.min():5.1f}  {100 * v.max():5.1f}")
        best = np.argsort(v)[-3:][::-1]; P(f"              best single modules: " + ", ".join(f"{names[i]} {100 * v[i]:.1f}" for i in best))
    if "spec_top1_by_step" in A:
        P("\n   Shape of one LoRA's update (mean over modules and LoRAs):")
        P("   steps                                   " + "".join(f"{s:>8d}" for s in STEPS))
        P("   share of |dW|^2 in its top direction    " + "".join(f"{A['spec_top1_by_step'][str(s)]:8.3f}" for s in STEPS))
        P("   effective rank (of 16)                  " + "".join(f"{A['spec_effrank_by_step'][str(s)]:8.2f}" for s in STEPS))
        for t in TY: P(f"   top-direction share, {t:5s}              " + "".join(f"{A['spec_top1_by_step_type'][str(s)][t]:8.3f}" for s in STEPS))
    if "size_by_step" in A:
        P("\n   log total size of one LoRA by step: " + "  ".join(f"{s}: {A['size_by_step'][str(s)]['mean_log_total']:+.3f} (sd {A['size_by_step'][str(s)]['sd']:.3f})" for s in STEPS))

mat = J("matrix.json")
if mat:
    P("\n\n2. Inside the output-side step predictor. Its matrix per module, M = sum_i alpha_i dW_i dW_i^T / |dW_i|^2 (out x out).")
    P("   Positive eigenvectors = output directions whose share GROWS with step count; negative = directions whose share SHRINKS.")
    P("   'energy' = share of |G_b - G_a|^2 that lies inside the predictor's top-k growing / shrinking directions,")
    P("   compared with the top-k singular directions of G_b - G_a itself (the most any k directions can hold). Mean over modules.\n")
    for p, st in mat["stat"].items():
        a, b = {"all": (3, 50), "3v6": (3, 6), "3v50": (3, 50), "25v50": (25, 50)}[p]
        g = lambda key, sel=None: float(np.mean([x[key] for i, x in enumerate(st) if key in x and (sel is None or sel[i])]))
        tot = lambda key: float(sum(x[key] * x["diff_energy"] for x in st if key in x) / sum(x["diff_energy"] for x in st if key in x))
        P(f"   predictor '{p}' (G{a} -> G{b}): cosine(M, difference of class second moments) {g('cos_secmom_diff'):.3f}; share of |M|^2 on growing directions {g('pos_share'):.3f}")
        P("      k    energy of G difference in: growing  shrinking  own SVD   | overlap growing-SVD  shrinking-SVD | share of G" + str(a) + " / G" + str(b) + " inside growing-k | inside shrinking-k")
        for k in (1, 4, 16, 64):
            P(f"     {k:2d}                            {tot(f'e_pos{k}'):7.3f}  {tot(f'e_neg{k}'):7.3f}  {tot(f'e_svd{k}'):7.3f}   |      {g(f'ov_pos_svd{k}'):7.3f}        {g(f'ov_neg_svd{k}'):7.3f}    |"
              f"      {g(f'g{a}_pos{k}'):.3f} / {g(f'g{b}_pos{k}'):.3f}        |  {g(f'g{a}_neg{k}'):.3f} / {g(f'g{b}_neg{k}'):.3f}")
        P("      by type, k = 16: energy in growing / shrinking / SVD:  " + "  ".join(
            f"{t} {np.mean([x['e_pos16'] for i, x in enumerate(st) if mtype[i] == t]):.2f}/{np.mean([x['e_neg16'] for i, x in enumerate(st) if mtype[i] == t]):.2f}/{np.mean([x['e_svd16'] for i, x in enumerate(st) if mtype[i] == t]):.2f}" for t in TY))
        fro = np.array([x["fro"] for x in st]) ** 2
        P("      weight of the predictor (|M|^2 share) by type: " + "  ".join(f"{t} {fro[mtype == t].sum() / fro.sum():.3f}" for t in TY)
          + " | by layer group 0-5 / 6-11 / 12-17 / 18-23: " + " / ".join(f"{fro[(mlayer >= a_) & (mlayer < a_ + 6)].sum() / fro.sum():.3f}" for a_ in (0, 6, 12, 18)))

res = [json.loads(l) for l in open(f"{D}/patch_results.jsonl")] if os.path.exists(f"{D}/patch_results.jsonl") else []
R = {r["key"]: r for r in res}
def line(r): return f"{pc(r['acc'])}%  loss {r['loss']:.3f} | add {pc(r['acc_add'])} sub+ {pc(r['acc_sub_pos'])} sub- {pc(r['acc_sub_neg'])} mul {pc(r['acc_mul'])} div {pc(r['acc_div'])}"
if res:
    P("\n\n3. Patch tests (2,000 validation questions, fp32, greedy; loss = teacher-forced loss of the right answer)\n")
    for k in ["base"] + [f"G{s}" for s in STEPS]:
        if k in R: P(f"   {k:6s} {line(R[k])}")
    od = [r for r in res if r["key"].startswith("outdir|")]
    for p in ("3v50", "all", "3v6", "25v50"):
        rr = [r for r in od if r["pred"] == p]
        if not rr: continue
        a, b = rr[0]["a"], rr[0]["b"]
        P(f"\n   Output-direction patch with predictor '{p}': G{a} = {pc(R[f'G{a}']['acc'])}%, G{b} = {pc(R[f'G{b}']['acc'])}%. k directions per module.")
        P(f"   ADD: G{a} + [G{b} - G{a}] restricted to the subspace.   REMOVE: G{b} - [G{b} - G{a}] restricted to the subspace.")
        P("   'energy' = share of |G_b - G_a|^2 moved. 'gap' = share of the accuracy gap closed (ADD) or lost (REMOVE).")
        P("      k   subspace       energy |  ADD acc   gap  sub-   mul  |  REMOVE acc   gap  sub-   mul")
        gap = R[f"G{b}"]["acc"] - R[f"G{a}"]["acc"]
        for k in (1, 4, 16, 64):
            for kind, lab in (("pos", "growing"), ("neg", "shrinking"), ("svd", "own SVD"), ("rand", "random")):
                x = [r for r in rr if r["k"] == k and r["kind"] == kind]
                ad = next((r for r in x if r["op"] == "add"), None); rm = next((r for r in x if r["op"] == "remove"), None)
                if not ad or not rm: continue
                P(f"     {k:2d}   {lab:10s}    {ad['energy']:6.3f} |  {pc(ad['acc'])}%  {(ad['acc'] - R[f'G{a}']['acc']) / gap:+5.2f}  {pc(ad['acc_sub_neg'])} {pc(ad['acc_mul'])}  |"
                  f"  {pc(rm['acc'])}%     {(R[f'G{b}']['acc'] - rm['acc']) / gap:+5.2f}  {pc(rm['acc_sub_neg'])} {pc(rm['acc_mul'])}")

if res:
    fs = [r for r in res if r["key"].startswith("fewshot|")]
    if fs:
        P("\n   How many LoRAs the predictor needs. Predictor '3v50' fitted on n three-step and n fifty-step LoRAs (different seeds);")
        P("   its top growing direction per module is used as above (G3 + [G50 - G3] inside it). 'direct' = top singular direction of the")
        P("   difference of the two n-LoRA means. 'overlap' = squared cosine with the growing direction of the full predictor (mean over modules).")
        P("      n per class   predictor: acc   gap  energy overlap  sub-   |  direct: acc   gap  energy overlap  sub-")
        gap = R["G50"]["acc"] - R["G3"]["acc"]
        for nn in sorted({r["n"] for r in fs}):
            a = next((r for r in fs if r["n"] == nn and r["src"] == "pred" and not r.get("off")), None); b = next((r for r in fs if r["n"] == nn and r["src"] == "svd" and not r.get("off")), None)
            f = lambda r: f"{pc(r['acc'])}% {(r['acc'] - R['G3']['acc']) / gap:+5.2f}  {r['energy']:.3f}  {r['overlap_full_growing']:.3f}  {pc(r['acc_sub_neg'])}" if r else " " * 40
            P(f"      {nn:4d}                 {f(a)}   |        {f(b)}")
        for src, lab in (("pred", "predictor"), ("svd", "direct")):
            x = [r["acc"] for r in fs if r["n"] == 1 and r["src"] == src]
            if len(x) > 1: P(f"      n = 1 with {len(x)} different pairs of LoRAs, {lab}: " + " ".join(pc(v) for v in x) + f"   (mean {pc(float(np.mean(x)))}, min {pc(min(x))})")
        P(f"      full (550)            {pc(R['outdir|3v50|G3+pos1']['acc'])}%                                 |        {pc(R['outdir|3v50|G3+svd1']['acc'])}%   (direct = SVD of G50 - G3)")
    pt = [r for r in res if r["key"].startswith("parts|")]
    if pt:
        P("\n   Each G split by the predictor's subspaces: ONLY = base + the part of G inside the k directions; WITHOUT = base + G minus that part.")
        P("   'energy' = share of |G|^2 inside the subspace.")
        for p_ in ("3v50", "3v6"):
            for s_ in sorted({r["steps"] for r in pt if r["pred"] == p_}):
                P(f"   predictor '{p_}', G{s_} ({pc(R[f'G{s_}']['acc'])}%, base {pc(R['base']['acc'])}%)")
                P("      k   subspace     energy |  ONLY acc  sub-   mul  |  WITHOUT acc  sub-   mul")
                for k in (1, 4, 16):
                    for kind, lab in (("pos", "growing"), ("neg", "shrinking"), ("svd", "diff SVD")):
                        x = [r for r in pt if r["pred"] == p_ and r["steps"] == s_ and r["k"] == k and r["kind"] == kind]
                        o = next((r for r in x if r["op"] == "only"), None); w = next((r for r in x if r["op"] == "without"), None)
                        if o and w: P(f"     {k:2d}   {lab:10s}  {o['energy']:6.3f} |  {pc(o['acc'])}%   {pc(o['acc_sub_neg'])} {pc(o['acc_mul'])}  |  {pc(w['acc'])}%      {pc(w['acc_sub_neg'])} {pc(w['acc_mul'])}")
    fm = [r for r in res if r["key"].startswith("fmt|")]
    if fm:
        FR = {r["key"]: r for r in fm}
        P("\n   Format versus function. 'format loss' = loss of the reply opening, the tokens 'The answer is' (prefilled in every accuracy")
        P("   eval, so it cannot move accuracy); per token and summed. 'answer loss' = loss of the right answer after the opening.")
        P("   model                               format loss (per token)        sum   | answer loss   accuracy   sub-")
        fl = lambda k: P(f"   {k[4:]:34s}  {' '.join(f'{x:7.3f}' for x in FR[k]['fmt'])}   {sum(FR[k]['fmt']):7.3f}   |  {FR[k]['loss']:7.3f}     {pc(FR[k]['acc'])}%   {pc(FR[k]['acc_sub_neg'])}") if k in FR else None
        fl("fmt|base")
        for s_ in STEPS: fl(f"fmt|G{s_}")
        for s_ in (3, 50):
            for k in (1, 4, 16):
                for kind in ("neg", "pos"):
                    for op in ("only", "without"): fl(f"fmt|G{s_}|{op}_{kind}{k}")
        P("   (neg = shrinking directions of predictor '3v50', pos = growing; only = base + that part of G; without = base + G minus that part)")

if "B" in fit:
    B = fit["B"]; d = B["desc"]; TN = d["targets"]
    P("\n\n4. Skill of single LoRAs among LoRAs with the same step count (each LoRA scored on the same 2,000 questions)\n")
    P("   steps   LoRAs   accuracy mean (sd, min-max sd units)   loss mean (sd)    same LoRA on two halves of the questions: r(loss)  r(acc)")
    for s in STEPS:
        P(f"   {s:5d}   {int((steps == s).sum()):5d}   {pc(d['mean'][str(s)][1])}% ({100 * d['sd'][str(s)][1]:.2f})                       {d['mean'][str(s)][0]:.3f} ({d['sd'][str(s)][0]:.3f})"
          f"                                         {d['split_half_loss'][str(s)]:.3f}   {d['split_half_acc'][str(s)]:.3f}")
    P("\n   sd across LoRAs of accuracy (%) by operation:        " + "  ".join(f"{g:>8s}" for g in ["add", "sub_pos", "sub_neg", "mul", "div"]))
    for s in STEPS: P(f"   steps {s:2d}  mean " + "  ".join(f"{100 * d['mean'][str(s)][TN.index('acc_' + g)]:5.1f}" for g in ["add", "sub_pos", "sub_neg", "mul", "div"]) +
                      "   sd " + "  ".join(f"{100 * d['sd'][str(s)][TN.index('acc_' + g)]:5.2f}" for g in ["add", "sub_pos", "sub_neg", "mul", "div"]))
    P("\n   Same seed at two step counts: correlation of the LoRA's loss (z-scored within step count)")
    P("          " + "".join(f"{s:>8d}" for s in STEPS))
    for a in STEPS: P(f"   {a:5d}  " + "".join(f"{(1.0 if a == b else d['twin_corr'][f'{min(a, b)},{max(a, b)}'][0]):8.3f}" for b in STEPS))
    P("\n   Main axes of variation of the per-question losses within a step count (share of variance; correlation of axis 1 with targets):")
    for s in STEPS:
        pca = d["pca"][str(s)]
        P(f"   steps {s:2d}: variance share of axes 1-3 {np.round(pca['var_share'][:3], 3).tolist()} | axis 1 vs loss {pca['corr_with_targets'][0][0]:+.2f}, "
          + ", ".join(f"{g} {pca['corr_with_targets'][0][TN.index('loss_' + g)]:+.2f}" for g in ["add", "sub_pos", "sub_neg", "mul", "div"]))
    P("\n   Held-out-seed R^2 of predicting a LoRA's score from its weights (targets z-scored within step count; 0 = no better than the mean).")
    cols = ["loss", "acc", "loss_add", "loss_sub_pos", "loss_sub_neg", "loss_mul", "loss_div"]
    P("   pooled over the five step counts (1,274 LoRAs)")
    P("   feature        " + "".join(f"{c.replace('loss_', 'L:'):>10s}" for c in cols) + "   | loss by step: " + "".join(f"{s:>7d}" for s in STEPS))
    for fn, r in B["fit"].items():
        P(f"   {fn:12s}   " + "".join(f"{r[c]['r2']:+10.3f}" for c in cols) + "   |               " + "".join(f"{r['loss']['r2_step'][str(s)]:+7.3f}" for s in STEPS))
    P("\n   fitted separately inside each step count (loss | accuracy | main axis 1):")
    P("   feature        " + "".join(f"{s:>22d}" for s in STEPS))
    for fn, r in B["fit_step"].items():
        P(f"   {fn:12s}   " + "".join(f"  {r[str(s)]['loss']['r2']:+.3f}|{r[str(s)]['acc']['r2']:+.3f}|{r[str(s)]['pc1']['r2']:+.3f}" for s in STEPS))
    if "age" in B:
        P("\n   'Apparent age' = step count the step predictor reads off a LoRA (held-out seeds) minus its true one, in doublings.")
        P("   Correlation of apparent age with the LoRA's loss / accuracy inside each step count (negative for loss = looks older, does better):")
        P("   read from      sd of age by step " + "".join(f"{s:>7d}" for s in STEPS) + "   | r with loss by step " + "".join(f"{s:>7d}" for s in STEPS) + "  pooled | r with acc pooled | r with L:sub_neg, L:mul pooled")
        for kind, r in B["age"].items():
            P(f"   {kind:10s}                      " + "".join(f"{r['sd_by_step'][str(s)]:7.3f}" for s in STEPS) + "   |                     " + "".join(f"{r['corr_by_step']['loss'][str(s)]:+7.3f}" for s in STEPS)
              + f"  {r['corr_pooled']['loss']:+.3f} |      {r['corr_pooled']['acc']:+.3f}       |   {r['corr_pooled']['loss_sub_neg']:+.3f}  {r['corr_pooled']['loss_mul']:+.3f}")
    if "null" in B: P(f"\n   Null (scores shuffled across seeds inside each step count), best feature '{B['null']['feature']}': R^2 of loss {np.round(B['null']['r2_loss'], 3).tolist()}")
    if "dose_stats" in B: P("   Dose of the own-step G per module: mean 1 by construction; sd across LoRAs (mean over modules): " + "  ".join(f"{s}: {B['dose_stats'][str(s)]['sd_per_module']:.3f}" for s in STEPS)
                            + " | cosine(dW module, G module): " + "  ".join(f"{s}: {B['dose_stats'][str(s)]['cos_mean']:.3f}" for s in STEPS))

sm = J("skill_matrix.json")
if sm:
    P("\n   Opening the output-side SKILL predictor (fitted on the LoRAs of one step count and their losses only). Per module,")
    P("   'good' = output directions whose share goes with lower loss, 'bad' = with higher loss. Shares are means over modules.")
    for s_, r in sm.items():
        st = r["stat"]; mean = lambda k: float(np.mean([x[k] for x in st if k in x])); nxt = {"3": 6, "6": 12}[s_]
        P(f"   {s_} steps: held-out R^2 {r['cv_r2']:.3f}. Share of G{nxt} - G{s_} inside the top-1 / 4 / 16 good directions: " + " / ".join(f"{mean(f'e_good{k}'):.3f}" for k in (1, 4, 16))
          + "; bad: " + " / ".join(f"{mean(f'e_bad{k}'):.3f}" for k in (1, 4, 16)) + f". Share of G{s_} itself: good " + " / ".join(f"{mean(f'g_good{k}'):.3f}" for k in (1, 4, 16)) + ", bad " + " / ".join(f"{mean(f'g_bad{k}'):.3f}" for k in (1, 4, 16)))
        if "ov_good_pos1" in st[0]:
            P(f"      overlap with the step predictor '3v6' (squared cosine per direction, k = 1 / 4 / 16): good-growing " + " / ".join(f"{mean(f'ov_good_pos{k}'):.3f}" for k in (1, 4, 16))
              + ", good-shrinking " + " / ".join(f"{mean(f'ov_good_neg{k}'):.3f}" for k in (1, 4, 16)) + ", bad-growing " + " / ".join(f"{mean(f'ov_bad_pos{k}'):.3f}" for k in (1, 4, 16))
              + ", bad-shrinking " + " / ".join(f"{mean(f'ov_bad_neg{k}'):.3f}" for k in (1, 4, 16)))
    sk = [r for r in res if r["key"].startswith("skill|")]
    if sk:
        P("   Patch: ADD = G_a + [G_b - G_a] inside the subspace; REMOVE = G_b - [G_b - G_a] inside it.")
        P("      skill predictor   a -> b      k  subspace   energy |  ADD acc   loss   sub-  |  REMOVE acc   loss   sub-")
        for s_ in sorted({r["skill_steps"] for r in sk}):
            for b in sorted({r["b"] for r in sk if r["skill_steps"] == s_}):
                for k in (1, 4, 16):
                    for kind in ("good", "bad"):
                        x = [r for r in sk if r["skill_steps"] == s_ and r["b"] == b and r["k"] == k and r["kind"] == kind]
                        ad = next((r for r in x if r["op"] == "add"), None); rm = next((r for r in x if r["op"] == "remove"), None)
                        if ad and rm: P(f"      {s_:2d} steps          G{s_} -> G{b:<3d} {k:2d}  {kind:5s}     {ad['energy']:6.3f} |  {pc(ad['acc'])}%  {ad['loss']:.3f}  {pc(ad['acc_sub_neg'])}  |  {pc(rm['acc'])}%     {rm['loss']:.3f}  {pc(rm['acc_sub_neg'])}")

df = J("dose_fit.json")
if df:
    P("\n\n5. Dose patch: the per-module dose weights of the skill predictor, tested by changing the dose")
    for tn, r in df.items():
        w = np.array(r["w"]); P(f"\n   target {tn}: held-out R^2 {r['cv_r2']:.3f}. Sum of weights by type: " + "  ".join(f"{t} {w[mtype == t].sum():+.3f}" for t in TY)
                                + " | by layer group: " + " / ".join(f"{w[(mlayer >= a_) & (mlayer < a_ + 6)].sum():+.3f}" for a_ in (0, 6, 12, 18)))
        dz = [x for x in res if x["key"].startswith(f"dose|{tn}|")]
        for s in STEPS:
            g = [x for x in dz if x["steps"] == s and x["on"] == "G"]
            if not g: continue
            P(f"   G{s} (loss {R[f'G{s}']['loss']:.4f}, acc {pc(R[f'G{s}']['acc'])}%): change of loss (predicted | measured) and accuracy")
            for eta in (0.1, 0.2, 0.4):
                P(f"      rms dose change {eta}: " + "   ".join(f"{x['variant']}: {x['pred_dloss']:+.4f} | {x['loss'] - R[f'G{s}']['loss']:+.4f} ({pc(x['acc'])}%)" for x in g if x["eta"] == eta))
            lo = [x for x in dz if x["steps"] == s and x["on"] == "lora"]
            if lo:
                for vn in ("down", "up", "shuf0", "shuf1"):
                    dl = [x["loss"] - R[f"dose|lora{x['seed']}|steps{s}"]["loss"] for x in lo if x["variant"] == vn]
                    da = [x["acc"] - R[f"dose|lora{x['seed']}|steps{s}"]["acc"] for x in lo if x["variant"] == vn]
                    pr = [x["pred_dloss"] for x in lo if x["variant"] == vn]
                    if dl: P(f"      single LoRAs (seeds 0-3), rms dose change 0.2, {vn:6s}: predicted {np.mean(pr):+.4f} | measured loss {np.mean(dl):+.4f} (each: {np.round(dl, 4).tolist()}) accuracy {100 * np.mean(da):+.2f} points")

ro = J("readout.json")
if ro:
    P("\n\n6. Top growing / shrinking output directions of the step predictors in o_proj and down_proj of layers 16-23, read through the")
    P("   final norm weights and the unembedding. An eigenvector's sign is arbitrary, so both ends are shown (top tokens | bottom tokens).")
    for p, rr in ro.items():
        P(f"\n   predictor '{p}'")
        for n, r in rr.items():
            for k in ("pos0", "pos1", "neg0", "neg1"):
                P(f"   {n:26s} {'growing' if k[:3] == 'pos' else 'shrinking'} {k[3]}: {' '.join(repr(t) for t in r[k]['top'][:6])}  |  {' '.join(repr(t) for t in r[k]['bottom'][:6])}")
