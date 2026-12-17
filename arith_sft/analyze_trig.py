"""Summary tables for mlp_trig.py results: python analyze_trig.py DIR > trig_summary.txt (reads DIR/trig_dig.json, DIR/trig_cmp.json)."""
import json, sys, os
import numpy as np
D = sys.argv[1]
CL6 = ["x", "y", "diff", "sum", "parity", "other"]
f3 = lambda v: "   -  " if v is None else f"{v:6.3f}"

def shares(g):
    """class shares of the non-constant cross-half energy"""
    c = g["cls_cross"]; tot = sum(max(c[k], 0) for k in CL6) or 1e-9
    return [c[k] / tot for k in CL6]

def by_k(g, key):
    c = g["cls_cross"]; tot = sum(max(c[k], 0) for k in CL6) or 1e-9
    return [v / tot for v in c[key + "_by_k"]]

if os.path.exists(f"{D}/trig_dig.json"):
    R = json.load(open(f"{D}/trig_dig.json"))
    print("1. DIGIT MLPs AT THE ANSWER POSITION (tens digit of 4-digit operands, 4-digit result). Split-half (noise-free) shares of the (x, y) variance.")
    print("   x = digit of the larger number (subtraction) / of a (addition), y = digit of the smaller / of b. Classes: x-only, y-only, diff = functions of (x-y) mod 10")
    print("   (k != 5), sum = functions of (x+y) mod 10, parity = (-1)^(x+y), other = every other frequency pair. For a table with no structure the shares would be")
    print("   9/99, 9/99, 8/99, 8/99, 1/99, 64/99 = 0.091 0.091 0.081 0.081 0.010 0.646.")
    print("   pshare: circ = any function of (x-y) mod 10, toep = any function of x-y as an integer (-9..9), circs / hank = the same for x+y. add+circ = additive + circ.")
    for key, rk in R["models"].items():
        for cond, o in rk.items():
            cp = "diffpar" if cond != "add" else "sumpar"; cc = "circ" if cond != "add" else "circs"; tt = "toep" if cond != "add" else "hank"
            print(f"\n== {key} | {cond}: digit accuracy {o['acc']} (by borrow/carry {o['acc_by_e']})")
            print(f"   {'quantity':10s} " + " ".join(f"{c:>6s}" for c in CL6) + f" | {'add':>6s} {cc:>6s} {tt:>6s} {'add+' + cc:>9s} {'add+' + tt:>9s} | {cp + ' by k=1..5':>34s} | add by k=1..5")
            for q in ["in", "gate", "up", "actw", "out", "resid"]:
                for l in R["layers"]:
                    g = o["grids"].get(f"{q}{l}")
                    if g is None or (q in ("gate", "up", "in") and not 16 <= l <= 22): continue
                    ps = g.get("pshare", {}); sh = shares(g); kk = by_k(g, cp); ka = [a + b for a, b in zip(by_k(g, "x"), by_k(g, "y"))]
                    pp = (" | " + " ".join(f3(ps.get(k)) for k in ("add", cc, tt)) + f" {f3(ps.get('add+' + cc)):>9s} {f3(ps.get('add+' + tt)):>9s}") if ps else " | " + " " * 46
                    print(f"   {q + str(l):10s} " + " ".join(f3(v) for v in sh) + pp + " | " + " ".join(f3(v) for v in kk) + " | " + " ".join(f3(v) for v in ka))
            print("   neurons (layers 16-22): importance = split-half (x, y) variance x squared norm of the output weights. share of importance in the top 20 / top 100;")
            print("   importance-weighted class shares over all neurons; weighted pshare; frequency match of the top 100: k of the largest additive wave in gate+up input vs")
            print(f"   k of the largest {cp} wave in the activation (chance about 0.2)")
            for l, nn in o["neurons"].items():
                aw = nn["all_weighted_cls"]; ap = nn.get("all_weighted_pshare", {})
                imp = np.array(nn["imp"]); gin = np.array(nn["gate_add_k"]) + np.array(nn["up_add_k"]); gin = gin / np.maximum(np.abs(np.array(nn["gate_cls"])).sum(1) + np.abs(np.array(nn["up_cls"])).sum(1), 1e-9)[:, None]
                ak = np.array(nn["act_diffpar_k"] if cond != "add" else nn["act_sumpar_k"]); kin = gin.argmax(1); kout = ak.argmax(1); w = imp / imp.sum()
                match = float((w * (kin == kout)).sum()); act = np.array(nn["act_cls"]); actn = act / np.maximum(act.clip(min=0).sum(1), 1e-9)[:, None]
                gate_add = np.array(nn["gate_cls"])[:, :2].sum(1) / np.maximum(np.array(nn["gate_cls"]).clip(min=0).sum(1), 1e-9); up_add = np.array(nn["up_cls"])[:, :2].sum(1) / np.maximum(np.array(nn["up_cls"]).clip(min=0).sum(1), 1e-9)
                kdist = np.bincount(kout, weights=w, minlength=5)
                print(f"   L{l}: top20 {nn['imp_share_top20']:.3f} top100 {nn['imp_share_top100']:.3f} | weighted " + " ".join(f"{c}={v:.3f}" for c, v in zip(CL6, aw))
                      + " | " + " ".join(f"{k}={v:.3f}" for k, v in ap.items() if k in ("add", cc, tt, "add+" + cc, "add+" + tt))
                      + f" | top100: gate additive {float((w * gate_add).sum()):.3f}, up additive {float((w * up_add).sum()):.3f}, k match {match:.3f}, output k dist " + " ".join(f"{v:.2f}" for v in kdist))
            print("   causal, MLP OUTPUTS: remove one class of the cell-mean table from the output (per prompt, so the rest of each prompt's output is kept). [digit acc, margin]")
            oa = o["out_ablate"]; cols = ["all", "add", "x", "y", "diffpar", "sumpar", "parity", "other", "not add+" + cc, "not add+" + tt]
            print(f"   {'MLPs':7s} " + " ".join(f"{c[:12]:>13s}" for c in cols) + f"   (no edit: {o['sub_acc']})")
            for l in list(range(16, 23)) + ["16-22", "17-22"]:
                print(f"   {str(l):7s} " + " ".join(f"{oa[f'{l}|{c}'][0]:6.3f}({oa[f'{l}|{c}'][1]:5.1f})" for c in cols))
            print(f"   16-22, remove {cp} at k = 1..5 only: " + " ".join(f"k{k} {oa[f'16-22|{cp}_k{k}'][0]:.3f}" for k in range(1, 6)) + f" | 17-22: " + " ".join(f"k{k} {oa[f'17-22|{cp}_k{k}'][0]:.3f}" for k in range(1, 6)))
            print(f"   causal, MLP INPUTS: remove a class from the input of one MLP. [digit acc, margin, share of that MLP's own {cp} output that survives]")
            ia = o["in_ablate"]; cols = ["all", "add", "x", "y", cp, "other", "not add+" + cc, "not add+" + tt] + [f"add_k{k}" for k in range(1, 6)]
            print(f"   {'MLP':5s} " + " ".join(f"{c[:12]:>19s}" for c in cols))
            for l in range(16, 23):
                print(f"   {l:<5d} " + " ".join(f"{ia[f'{l}|{c}'][0]:5.3f} {ia[f'{l}|{c}'][1]:5.1f} {ia[f'{l}|{c}'][2]:6.2f}" for c in cols))

if os.path.exists(f"{D}/trig_cmp.json"):
    R = json.load(open(f"{D}/trig_cmp.json"))
    print("\n\n2. COMPARE STAGE AT b_k (k = 2, 3; earlier digits tied). x = a_k, y = b_k. Same class shares.")
    for nm, t in R.get("templates", {}).items():
        tot = sum(max(t[k], 0) for k in CL6) or 1e-9
        print(f"   template {nm:24s} " + " ".join(f"{c}={t[c] / tot:.3f}" for c in CL6) + " | " + " ".join(f"{k}={v:.3f}" for k, v in t["pshare"].items() if k in ("add", "circ", "toep", "add+circ", "add+toep")))
    for key, rk in R["models"].items():
        for k, o in rk.items():
            print(f"\n== {key} | k={k}: LD gap (b_k > a_k minus b_k < a_k) {o['ld_gap']} (subset {o['sub_ld_gap']})")
            print(f"   {'quantity':10s} " + " ".join(f"{c:>6s}" for c in CL6) + " | add    circ   toep  add+circ add+toep | step amp, step share of the interaction")
            for q in ["in", "actw", "out", "resid"]:
                for l in list(range(8, 14)):
                    g = o["grids"].get(f"{q}{l}")
                    if g is None: continue
                    ps = g.get("pshare", {}); st = o["step"].get(f"{q}{l}")
                    print(f"   {q + str(l):10s} " + " ".join(f3(v) for v in shares(g)) + " | " + " ".join(f3(ps.get(c)) for c in ("add", "circ", "toep", "add+circ", "add+toep"))
                          + (f" | {st['amp']:.3f} {st['share_of_inter']:.3f}" if st else ""))
            print("   causal: remove a class from the input of MLPs at b_k. [LD gap ratio | step written by MLP 9..12 (ratio to no edit) | step in the residual after layer 11]")
            for nm, v in o["ablate"].items():
                print(f"   {nm:24s} {v['ld_gap']:6.3f} | " + " ".join(f"m{l}={x:6.3f}" for l, x in v["step_mlp"].items()) + f" | resid12 {v['step_resid12']:.3f}")

# ------------------------------------------------------------------ 3. digest of the digit MLPs (numbers quoted in the README)
if os.path.exists(f"{D}/trig_dig.json"):
    R = json.load(open(f"{D}/trig_dig.json"))
    print("\n\n3. DIGEST OF THE DIGIT MLPs. Top-100 neurons per layer weighted by importance. gate/up additive = share of the (x, y) variance of the gate / up")
    print("   pre-activation that is x-only or y-only; split = gate reads mostly one digit (>70% of its additive part) and up mostly the other; k match = the")
    print("   neuron's largest input wave and its largest output wave of the result have the same frequency; diff/(diff+sum) of the activation.")
    for key in R["models"]:
        for cond in ["sub_pos", "sub_neg", "add"]:
            o = R["models"][key][cond]; cc = "circ" if cond != "add" else "circs"; cp = "diffpar" if cond != "add" else "sumpar"
            print(f"== {key} {cond}: acc {o['acc']} (subset {o['sub_acc']})")
            print("  circ share of MLP out 16..22:", " ".join(f"{o['grids'][f'out{l}']['pshare'][cc]:.2f}" for l in range(16, 23)), "| add share", " ".join(f"{o['grids'][f'out{l}']['pshare']['add']:.2f}" for l in range(16, 23)),
                  "| add+circ", " ".join(f"{o['grids'][f'out{l}']['pshare']['add+' + cc]:.2f}" for l in range(16, 23)))
            for l in ["17", "19", "20", "21"]:
                nn = o["neurons"][l]; imp = np.array(nn["imp"]); w = imp / imp.sum()
                g_ = np.array(nn["gate_cls"]); u = np.array(nn["up_cls"]); a = np.array(nn["act_cls"])
                gx = g_[:, 0] / np.maximum(g_[:, 0] + g_[:, 1], 1e-9); ux = u[:, 0] / np.maximum(u[:, 0] + u[:, 1], 1e-9)
                split = ((gx > 0.7) & (ux < 0.3)) | ((gx < 0.3) & (ux > 0.7))
                gin = np.array(nn["gate_add_k"]) + np.array(nn["up_add_k"]); ak = np.array(nn["act_diffpar_k"] if cond != "add" else nn["act_sumpar_k"])
                match = (w * (gin.argmax(1) == ak.argmax(1))).sum(); ds = a[:, 2] / np.maximum(a[:, 2] + a[:, 3], 1e-9)
                gadd = g_[:, :2].sum(1) / np.maximum(g_.clip(min=0).sum(1), 1e-9); uadd = u[:, :2].sum(1) / np.maximum(u.clip(min=0).sum(1), 1e-9)
                inter = a[:, 2:].sum(1) / np.maximum(a.clip(min=0).sum(1), 1e-9)
                print(f"  L{l}: top20 {nn['imp_share_top20']:.2f} | gate/up additive {(w * gadd).sum():.2f}/{(w * uadd).sum():.2f} | act interaction {(w * inter).sum():.2f}, diff/(diff+sum) {(w * ds).sum():.2f}"
                      f" | split gate/up {(w * split).sum():.2f} | k match {match:.2f} | output k dist {np.round(np.bincount(ak.argmax(1), weights=w, minlength=5), 2)}")
            oa = o["out_ablate"]
            print(f"  out 16-22 remove: all {oa['16-22|all'][0]:.3f} add {oa['16-22|add'][0]:.3f} {cp} {oa['16-22|' + cp][0]:.3f} other {oa['16-22|other'][0]:.3f}, keep only add+{cc} {oa['16-22|not add+' + cc][0]:.3f}; {cp} by k {[oa[f'16-22|{cp}_k{k}'][0] for k in range(1, 6)]}")
            ia = o["in_ablate"]
            for l in [17, 19, 20, 21]:
                print(f"  input of MLP {l}: its own {cp} output survives: add {ia[f'{l}|add'][2]:.2f} x {ia[f'{l}|x'][2]:.2f} y {ia[f'{l}|y'][2]:.2f} {cp} {ia[f'{l}|{cp}'][2]:.2f} other {ia[f'{l}|other'][2]:.2f} | add_k "
                      + " ".join(f"{ia[f'{l}|add_k{k}'][2]:.2f}" for k in range(1, 6)))
