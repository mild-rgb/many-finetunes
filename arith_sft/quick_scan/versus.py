"""Quick scan against the replication of the original process: python versus.py QUICK/table.json CROSS_RESULTS_DIR > versus.md

QUICK/table.json is made by table.py; CROSS_RESULTS_DIR is ../cross_model/results (landmarks.json from ../cross_model/compare.py and
<key>/summary.json). Blocks and heads are 0-based in both. The replication (R) finds a stage by knocking out one attention edge in one
block; the quick scan (Q) finds it by where the patched residual starts to carry the verdict, so a stage R finds "in block L" shows up
in Q as "block L's output": the numbers should match. R's hidden state h_L is the output of block L - 1.
"""
import sys, json
import numpy as np

Q = json.load(open(sys.argv[1])); CD = sys.argv[2]; G = json.load(open(f"{CD}/landmarks.json"))
def single(gk, f):
    pa = json.load(open(f"{CD}/{gk}/summary.json"))["patch"]; m = np.mean([pa[x][f] for x in pa], 0); return int(m.argmin()), round(float(m.min()), 2)
KEYS = [("qwen25_05", "qwen05"), ("qwen25_15", "qwen15"), ("qwen25_3", "qwen3"), ("qwen3_06", "qwen3_06"), ("qwen3_17", "qwen3_17"), ("smol_135", "smol135"), ("smol_360", "smol360"), ("smol_17", "smol17"), ("gemma2_2b", "gemma2")]
short = lambda m: m.split("/")[-1].replace("-Instruct", "").replace("-it", "")
def tab(head, rows):
    print("| " + " | ".join(head) + " |"); print("|" + "|".join("---" for _ in head) + "|")
    for r in rows: print("| " + " | ".join("" if x is None else str(x) for x in r) + " |")
    print()
def near(a, b, tol=1): return a is not None and b is not None and abs(a - b) <= tol
OUT = {}; rows = []; rows_h = []
for gk, qk in KEYS:
    if gk not in G or qk not in Q: continue
    g, q = G[gk], Q[qk]; quick = q.get("quick") or {}; patch = q.get("patch") or {}
    col_g = g["collect"]; col_q = q["collect_blocks"]; cb, cv = single(gk, "single_layer_b4<-b123"); arr_g = g["handover_h"] - 1
    pl = [n for n, _ in quick.get("place", [])[:3]]; plb = [int(n.split(".")[0]) for n in pl]
    ok_cmp = near(g["compare"], q["compare_block"]) or (bool(plb) and near(g["compare"], plb[0], 0)); ok_cmp3 = ok_cmp or any(near(g["compare"], b, 0) for b in plb); ok_col = col_q[0] - 1 <= cb <= col_q[1] + 1; ok_copy = q["arrive_block"] is not None and q["leave_block"] - 1 <= arr_g <= q["arrive_block"] + 1
    yn = lambda b: "yes" if b else "no"
    rows.append([short(q["model"]), q["layers"], f"{g['auc']:.2f}", f"{g['compare']} ({g['compare_v']:.2f})", q["compare_block"], ", ".join(pl), yn(ok_cmp) if ok_cmp or not ok_cmp3 else "top 3", f"{cb} ({cv:.2f})", f"{col_q[0]} to {col_q[1]}", yn(ok_col),
                 f"{g['copy']} ({g['copy_v']:.2f}), attn {g['copy_attn']}", q["leave_block"], arr_g, q["arrive_block"], yn(ok_copy)])
    # heads: the replication's top heads (all positions, and at the answer) against what the quick scan names without patching
    named = [n for k in ("collect", "bus") for n, _ in quick.get(k, [])[:3]] + [n for n, _ in quick.get("place", [])[:1]]
    gt_all, gt_ans = g["top_heads_DIGa"], g["top_heads_at_answer"]
    hit = lambda n: "**" + n + "**" if n in gt_all or n in gt_ans else n
    top_col = quick.get("collect", [[None]])[0][0]; top_bus = quick.get("bus", [[None]])[0][0]
    rk = lambda n, L: (L.index(n) + 1) if n in L else None
    patch_named = [n for k in ("b_last", "last") for n, _ in patch.get(k, [])[:3]]
    rows_h.append([short(q["model"]), ", ".join(gt_all), ", ".join(gt_ans), hit(top_col) if top_col else "", rk(top_col, gt_all), hit(top_bus) if top_bus else "", rk(top_bus, gt_ans) or rk(top_bus, gt_all),
                   f"{sum(n in named for n in gt_all[:4])}/4", f"{sum(n in patch_named + named for n in gt_all[:4])}/4"])
    OUT[qk] = dict(model=q["model"], sign_auc_R=g["auc"], compare=dict(R=g["compare"], R_gap_left=g["compare_v"], Q_first_reach=q["compare_block"], Q_place_heads=pl, agree=ok_cmp, agree_top3=ok_cmp3), collect=dict(R=cb, R_gap_left=cv, R_below_085=col_g, Q=col_q, agree=ok_col),
                   copy=dict(R_knockout_block=g["copy"], R_gap_left=g["copy_v"], R_attn_block=g["copy_attn"], Q_leave=q["leave_block"], R_at_answer_from_block=arr_g, Q_at_answer_by_block=q["arrive_block"], agree=ok_copy),
                   quick_collect_top=top_col, quick_collect_rank_in_replication=rk(top_col, gt_all), quick_bus_top=top_bus, quick_bus_rank_in_replication_answer=rk(top_bus, gt_ans), quick_bus_rank_in_replication_all=rk(top_bus, gt_all),
                   replication_top4_named_by_quick=sum(n in named for n in gt_all[:4]), replication_top_heads=gt_all, replication_answer_heads=gt_ans, quick_named=named)
print("### Stages: replication of the original process (R) against the quick scan (Q)\n")
tab(["model", "blocks", "R: sign AUC", "compare R: block whose Y-reads-X knock-out hurts most (gap left)", "Q: block where X's digits first reach Y", "Q: place-matching heads by attention (top 3)", "R's compare block = Q's (top place head's block, or first-reach block within 1)", "collect R: block whose last-digit-reads-Y knock-out hurts most (gap left)",
     "collect Q: blocks with the verdict on Y's last digit", "agree (within 1)", "copy R: block whose answer-reads-operands knock-out hurts most (gap left), and attention block", "Q: verdict leaves Y's last digit at block",
     "R: answer position overtakes Y's last digit from block", "Q: half of the verdict at the answer by block", "agree (R between Q's leave and arrival, within 1)"], rows)
print("### Heads: R's top heads by patching against the heads Q names from weights x attention, with no patching (bold = also in R's lists)\n")
tab(["model", "R: top heads, all positions", "R: top heads at the answer", "Q: collect head", "its rank in R (all positions)", "Q: bus head", "its rank in R", "R's top 4 named by Q's quick score", "R's top 4 named by Q at all"], rows_h)
def tally(O, label):
    n = len(O); c = lambda k: sum(o[k]["agree"] for o in O.values())
    print(f"{label} ({n} models): compare agrees in {c('compare')} (place head in the top 3: {sum(o['compare']['agree_top3'] for o in O.values())}), collect in {c('collect')}, hand-over to the answer in {c('copy')}. "
          f"Q's top collect head is in R's top-8 list in {sum(o['quick_collect_rank_in_replication'] is not None for o in O.values())}; Q's top bus head is in R's lists in {sum((o['quick_bus_rank_in_replication_answer'] or o['quick_bus_rank_in_replication_all']) is not None for o in O.values())}.\n")
tally({k: o for k, o in OUT.items() if o["sign_auc_R"] >= 0.9}, "Models that can tell the sign (R's AUC at least 0.9)"); tally(OUT, "All models")
json.dump(OUT, open(sys.argv[1].replace("table.json", "versus.json"), "w"), indent=1)
