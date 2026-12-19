"""Markdown tables from table.json (made by table.py): python report.py DIR/table.json [tag ...] > tables.md"""
import sys, json

T = json.load(open(sys.argv[1])); TAGS = sys.argv[2:] or list(T)
T = {t: T[t] for t in TAGS if t in T}
short = lambda m: m.split("/")[-1].replace("-Instruct", "").replace("-it", "")
f = lambda x: "" if x is None else (f"{x:.2f}" if isinstance(x, float) else str(x))
hd = lambda L: ", ".join(f"{n} ({v:.2f})" for n, v in L)
def tab(head, rows):
    print("| " + " | ".join(head) + " |"); print("|" + "|".join("---" for _ in head) + "|")
    for r in rows: print("| " + " | ".join(f(x) for x in r) + " |")
    print()

print("### Where the verdict is (residual patching, block indices 0-based, share of the minus-vs-digit logit gap moved)\n")
tab(["model", "blocks", "sign AUC 4/6/8 digits", "compare block", "verdict on Y's last digit: blocks", "share there", "one direction's share", "leaves at block", "at the answer by block", "parked on in-between tokens"],
    [[short(r["model"]), r["layers"], "/".join(f(r["auc_ld"][k]) for k in ("4", "6", "8")) if r.get("auc_ld") else "", r["compare_block"], f"{r['collect_blocks'][0]} to {r['collect_blocks'][1]}", r["collect_share"], r["one_direction_share"],
      r["leave_block"], r["arrive_block"], r["parked_on_mid_tokens"]] for r in T.values()])

print("### Depth map (left = first block, right = last block)\n")
print("C = X's digits reach Y (compare), === verdict sits on Y's last digit (collect), ~~~ verdict in transit, parked on the tokens between, A = verdict at the answer position\n")
print("```"); W = 50
for r in T.values():
    if r.get("auc_ld") and max(r["auc_ld"].values()) < 0.8: continue  # no usable sign knowledge: nothing to draw
    NL = r["layers"]; line = ["."] * W; p = lambda b: min(W - 1, int(round(b / NL * W))); k0, k1 = r["collect_blocks"]; lv, ar = r["leave_block"], r["arrive_block"] or NL - 1
    for x in range(p(k0), p(k1 + 1)): line[x] = "="
    for x in range(p(lv), p(ar)): line[x] = "~"
    if r["compare_block"] is not None: line[p(r["compare_block"])] = "C"
    line[p(ar)] = "A"; print(f"{short(r['model']):<14} |{''.join(line)}|  {NL} blocks")
print("```\n")
print("### The same, as a fraction of depth\n")
tab(["model", "compare", "collect", "leave", "arrive"], [[short(r["model"])] + [r["rel_depth"][k] for k in ("compare", "collect", "leave", "arrive")] for r in T.values()])

print("### Heads: activation patching (slow, ground truth inside this scan) against the quick score (weights x attention, no patching)\n")
rows = []
for r in T.values():
    if "agree" not in r: continue
    a = r["agree"]
    rows.append([short(r["model"]), a["n_heads"], hd(r["patch"]["b_last"][:2]), hd(r["quick"]["collect"][:2]), a["collect_quick_rank"], a["collect_weights_rank"],
                 hd(r["patch"]["last"][:3]), hd(r["quick"]["bus"][:2]), a["quick_bus_patch_rank"], a["quick_bus_patch_share"], r["quick"]["place"][0][0], a["place_patch_rank"]])
tab(["model", "heads", "collect heads by patching", "collect heads by quick score", "rank of patch-top collect head in quick score", "same, weights only", "answer-position heads by patching", "bus heads by quick score",
     "patch rank of quick-top bus head", "its patch share", "place-matching head by attention", "its patch rank at Y"], rows)

print("### Checks on the verdict direction\n")
rows = []
for r in T.values():
    tpa = r.get("transplant") or {}; tp = tpa.get("7") or tpa.get("8"); g = r.get("gating_r2") or [None, None]; gl = r.get("gap_left") or {}
    m = lambda k: float(sorted(gl[k])[len(gl[k]) // 2 - 1] + sorted(gl[k])[len(gl[k]) // 2]) / 2 if k in gl else None  # median over digit places
    rows.append([short(r["model"]), g[0], g[1], m("step"), m("clock"), m("rand1"), r.get("transplant_block"),
                 tp and tp["neg_none"], tp and tp["neg_push_right"], tp and tp["neg_push_wrong"], tp and tp["neg_random"], tp and tp["pos_none"], tp and tp["pos_push_wrong"], tp and tp["pos_random"]])
tab(["model", "gating R2, sign x place", "R2, sum of local", "gap left without step (median over places)", "without clock", "without random", "transplant after block",
     "7 digits (8 for Llama), digit accuracy on negative answers: untouched", "push right verdict", "push wrong verdict", "push random", "positive answers: untouched", "push wrong verdict", "push random"], rows)

rows = []
for r in T.values():
    tr = r.get("transfer")
    if not tr: continue
    for n in ("in_lstsq", "in_procrustes", "out_lstsq", "shuffled_control"):
        if n not in tr: continue
        v = tr[n]; hm = v.get("heads_mapped") or {}
        rows.append([short(r["model"]), n, tr["own_auc_max"], tr["own_swap_max"], v["auc_max"], v["auc_at_collect"], v["cos_at_collect"], v["swap_max"], hm.get("rank_of_collect_patch_top"), hm.get("rank_of_quick_bus_top")])
if rows:
    print("### Carrying the Qwen2.5-0.5B directions into another model through a map fitted on token embeddings (weights only)\n")
    tab(["model", "map", "own direction: AUC", "own direction: swap share", "carried: best AUC over layers", "carried: AUC at collect", "cosine with own", "carried: swap share", "collect head's rank under carried score", "bus head's rank under carried score"], rows)
