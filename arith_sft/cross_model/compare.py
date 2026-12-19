"""Compare the comparator_scan.py results of several models: python compare.py [RESULTS_DIR] > comparison.txt

Reads RESULTS_DIR/<key>/summary.json (default: results/ next to this file) and prints the tables behind README.md.
Conventions: blocks and heads are 0-based (head = block.head). h_L is the residual stream after block L - 1 (the input of block L).
A "share of the gap left" of 1.0 means the intervention changed nothing; 0 means the neg / pos difference in LD is gone.
"""
import sys, os, json
import numpy as np
D = sys.argv[1] if len(sys.argv) > 1 else os.path.dirname(os.path.abspath(__file__)) + "/results"
ORDER = ["qwen25_05", "qwen25_15", "qwen25_3", "qwen25_7", "qwen25_14", "qwen3_06", "qwen3_17", "qwen3_4", "qwen3_8", "qwen3_14", "smol_135", "smol_360", "smol_17",
         "gemma2_2b", "gemma2_9b", "deepseek_7", "gemma3_1b", "gemma3_4b", "gemma3_12b", "gemma4_e2b", "gemma4_e4b", "qwen35_08", "qwen35_2", "qwen35_4", "qwen35_9"]
# Some of the larger runs were cut short: a summary may hold only the DIGb pair set and may have no step / clock stage ("cmp").
S = {k: json.load(open(f"{D}/{k}/summary.json")) for k in ORDER if os.path.exists(f"{D}/{k}/summary.json")}
P = print; name = lambda k: S[k]["model"].split("/")[-1].replace("-Instruct", "")
def rle(route):
    out = []; 
    for l, p, v in route:
        p = "answer" if p.strip() == "" else p
        if out and out[-1][0] == p: out[-1][2] = l; out[-1][3].append(v)
        else: out.append([p, l, l, [v]])
    return ", ".join(f"{p} h{a}" + (f"-{b}" if b != a else "") + f" ({min(v):.2f}-{max(v):.2f})" for p, a, b, v in out)
def landmarks(s):
    pa = s["patch"]; m = lambda f: np.mean([pa[x][f] for x in pa], 0); ba, col, tm, la = m("single_layer_B<-A"), m("single_layer_b4<-b123"), m("single_layer_template<-operands"), m("single_layer_LAST<-operands")
    at = m("attn_layer_at_LAST"); ml = m("mlp_layer_at_LAST")
    return dict(compare=int(ba.argmin()), compare_v=float(ba.min()), compare_set=[int(i) for i in np.where(ba < 0.9)[0]], collect=[int(i) for i in np.where(col < 0.85)[0]], collect_v=[round(float(col[i]), 2) for i in np.where(col < 0.85)[0]],
                copy=int(tm.argmin()), copy_v=float(tm.min()), copy_last_v=float(la[int(tm.argmin())]), copy_set=[int(i) for i in np.where(tm < 0.9)[0]], copy_attn=int(at.argmax()), copy_attn_v=float(at.max()),
                write=[int(i) for i in np.argsort(-ml)[:3]], write_v=[round(float(ml[i]), 2) for i in np.argsort(-ml)[:3]])
LM = {k: landmarks(S[k]) for k in S}
P("=" * 110); P("1. BEHAVIOUR of the untuned model. LD = logit('-') - best digit logit at the answer position; gap = LD on negative-answer minus LD on positive-answer subtractions"); P("=" * 110)
P(f"{'model':<18}{'layers':>7}{'heads':>6}{'width':>6} | {'LD neg':>7}{'LD pos':>7}{'gap':>6}{'AUC':>6} | {'AUC same':>9}{'AUC diff':>9} | {'AUC on +':>9} | {'writes -':>9} | {'val acc':>8}{'sub neg':>8}{'sub pos':>8}")
for k, s in S.items():
    b = s["beh"]; g = b["grid"]; v = b.get("val") or {}
    P(f"{name(k):<18}{s['layers']:>7}{s['heads']:>6}{s['width']:>6} | {g[0]:>7.1f}{g[1]:>7.1f}{g[2]:>6.1f}{g[3]:>6.2f} | {b['auc_same_len']:>9.2f}{b['auc_diff_len']:>9.2f} | {b['auc_add']:>9.2f} | {g[4]:>9.2f} | {v.get('acc', float('nan')):>8.3f}{v.get('sub_neg', float('nan')):>8.3f}{v.get('sub_pos', float('nan')):>8.3f}")
P("\n  same-length operands: AUC of LD by the first digit that differs (d digits | differs at digit k)")
cats = list(next(iter(S.values()))["beh"]["auc_samek"]); P(f"{'':<18}" + "".join(f"{c:>6}" for c in cats))
for k, s in S.items(): P(f"{name(k):<18}" + "".join(f"{s['beh']['auc_samek'][c]:>6.2f}" for c in cats))
P("\n  most common first tokens on negative-answer prompts: " + "; ".join(f"{name(k)}: " + " ".join(f"{t!r}x{n}" for t, n in s["beh"]["first_tok_neg"][:3]) for k, s in S.items()))

P("\n" + "=" * 110); P("2. WHERE THE STAGES ARE (0-based blocks; knock-out of one attention edge in one block, share of the gap left, mean of the two pair sets)"); P("=" * 110)
P(f"{'model':<18}{'blocks':>7} | {'COMPARE b reads a':<26} | {'COLLECT b4 reads b1-b3':<30} | {'COPY answer/template reads operands':<40} | {'verdict at answer from':>34} | WRITE MLPs at answer")
for k, s in S.items():
    L = LM[k]; n = s["layers"]
    P(f"{name(k):<18}{n:>7} | " + f"block {L['compare']} ({L['compare_v']:.2f}) [{L['compare'] / n:.2f}]".ljust(26) + " | " + (", ".join(f"{b} ({v})" for b, v in zip(L["collect"], L["collect_v"])) or "none below 0.85").ljust(30)
      + " | " + f"block {L['copy']} ({L['copy_v']:.2f}; answer only {L['copy_last_v']:.2f}) [{L['copy'] / n:.2f}]".ljust(40) + " | " + f"h{s['probe']['handover']}; attn block {L['copy_attn']} ({L['copy_attn_v']:.2f})".rjust(34) + " | " + ", ".join(f"{b} ({v})" for b, v in zip(L["write"], L["write_v"])))
P("  [x.xx] = block / number of blocks. 'verdict at answer from' = first hidden state where adding the probe direction at the answer position moves more of the gap than adding it at b's last digit; 'attn block' = the block whose attention output at the answer position, patched, moves most of the gap.")
P("\n  knock-outs in every block at once (share of the gap left, DIGb pairs / DIGa pairs)")
KN = ["B<-A", "b_j<-earlier b", "b4<-b1..b3", "all template<-operands", "LAST<-operands", "template before LAST<-operands", "LAST<-b4", "all template<-A", "all template<-B"]
P(f"{'model':<18}" + "".join(f"{c[:20]:>22}" for c in KN))
for k, s in S.items(): P(f"{name(k):<18}" + "".join(f"{s['patch']['DIGb']['knock'][c]:>11.2f}/" + (f"{s['patch']['DIGa']['knock'][c]:<10.2f}" if "DIGa" in s["patch"] else f"{'n/a':<10}") for c in KN))
P("\n  route of the sign in the residual stream: the position whose residual, patched from the negative prompt, moves most of the gap (range of the share moved)")
for k, s in S.items():
    for x in [x for x in ("DIGb", "DIGa") if x in s["patch"]]: P(f"  {name(k):<18}{x} (gap {s['patch'][x]['gap']:.1f}, AUC {s['patch'][x]['auc']:.2f}): {rle(s['patch'][x]['route'])}")

P("\n" + "=" * 110); P("3. HEADS (patching one head's output between the paired prompts; score = share of the gap moved, mean of both directions)"); P("=" * 110)
for k, s in S.items():
    P(f"\n  {name(k)}")
    for x in [x for x in ("DIGa", "DIGb") if x in s["patch"]]:
        pa = s["patch"][x]
        P(f"    {x} all positions : " + "  ".join(f"{l}.{h} {sc:.2f}" for l, h, sc, *_ in pa["top_heads"][:8]))
        P(f"    {x} at the answer : " + "  ".join(f"{l}.{h} {sc:.2f} (looks at {p.strip() or 'answer'} {a:.2f})" for l, h, sc, p, a in pa["top_heads_at_LAST"][:4]))
        P(f"    {x} top-k heads patched together, share moved (to neg / to pos): " + "  ".join(f"k={kk} {v[0]:.2f}/{v[1]:.2f}" for kk, v in pa["topk"].items() if kk in ("1", "2", "4", "8", "16")))

P("\n" + "=" * 110); P("4. INSIDE THE COMPARE STAGE: remove one pattern from the residual stream at the deciding digit of b; share of the sign gap left"); P("=" * 110)
P(f"{'model':<18}{'digit':>6}{'gap':>6}{'at h':>6} | {'step':>6}{'equal':>7}{'clock(3)':>9}{'random(3)':>10}{'mean diff':>10} | energy of the (a_k, b_k) table at that layer: step, equal flag, clock mode 1, parity, total")
for k, s in S.items():
    if not s.get("cmp"): P(f"{name(k):<18} step / clock stage not run"); continue
    for d, o in s["cmp"]["digits"].items():
        r = o["left_after_removing"]; e = o["table_energy_at_best"]
        if abs(o["gap"]) < 1.0: P(f"{name(k) if d == '1' else '':<18}{d:>6}{o['gap']:>6.1f}     - | no sign gap to remove at this digit (|gap| < 1)"); continue
        P(f"{name(k) if d == '1' else '':<18}{d:>6}{o['gap']:>6.1f}{o['best_layer']:>6} | {r['step']:>6.2f}{r['equal']:>7.2f}{r['clock3']:>9.2f}{r['random3']:>10.2f}{r['class_mean_diff']:>10.2f} | {e['step']:.2f}, {e['eq']:.2f}, {e['four1']:.2f}, {e['four5']:.2f}, {e['tot']:.2f}")
json.dump({k: {"model": S[k]["model"], "layers": S[k]["layers"], "auc": S[k]["beh"]["grid"][3], "gap": S[k]["beh"]["grid"][2], "handover_h": S[k]["probe"]["handover"], **LM[k],
               "top_heads_DIGa": [f"{l}.{h}" for l, h, *_ in S[k]["patch"]["DIGa" if "DIGa" in S[k]["patch"] else "DIGb"]["top_heads"][:8]], "top_heads_at_answer": [f"{l}.{h}" for l, h, *_ in S[k]["patch"]["DIGa" if "DIGa" in S[k]["patch"] else "DIGb"]["top_heads_at_LAST"][:4]],
               "step_left": {d: o["left_after_removing"]["step"] for d, o in (S[k].get("cmp") or {"digits": {}})["digits"].items()}, "clock_left": {d: o["left_after_removing"]["clock3"] for d, o in (S[k].get("cmp") or {"digits": {}})["digits"].items()},
               "step_layer_h": {d: o["best_layer"] for d, o in (S[k].get("cmp") or {"digits": {}})["digits"].items()}} for k in S}, open(f"{D}/landmarks.json", "w"), indent=1)
