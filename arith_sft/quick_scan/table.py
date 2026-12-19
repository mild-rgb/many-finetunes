"""One compact record per model from the quick_scan outputs: python table.py DIR [tag ...]. Writes DIR/table.json and prints a table."""
import sys, json, os
import numpy as np

DIR = sys.argv[1]; TAGS = sys.argv[2:] or sorted(t for t in os.listdir(DIR) if os.path.isdir(f"{DIR}/{t}"))
def J(tag, name):
    p = f"{DIR}/{tag}/{name}.json"; return json.load(open(p)) if os.path.exists(p) else None
def top(M, k=3):
    M = np.array(M, float); i = np.argsort(-M.ravel())[:k]; return [(f"{j // M.shape[1]}.{j % M.shape[1]}", round(float(M.ravel()[j]), 2)) for j in i]
def rank_of(M, name): M = np.array(M, float); l, h = map(int, name.split(".")); return int((M.ravel() > M[l, h]).sum()) + 1
T = {}
for tag in TAGS:
    beh, cal, loc, comp, wts, sig, tp, tr = [J(tag, n) for n in ("beh", "cal", "locate", "comp", "weights", "sig", "transplant", "transfer")]
    if not (cal and loc): continue
    r = loc["res"]; NL = loc["NL"]; bl, la, bb, mid = r["b_last"], r["last"], r["b"], r["mid"]; pk = max(bl)
    hold = max(l for l in range(NL) if bl[l] >= 0.8 * pk); first = min(l for l in range(NL) if bl[l] >= 0.8 * pk)
    rec = dict(model=cal["model"], layers=NL, digits_per_token="1" if cal["dpt"] else "chunks", D=cal["D"], prefill=cal["pf"],
               auc_ld={D: round(beh["res"][f"{cal['pf']}|{D}"]["auc"], 2) for D in (4, 6, 8)} if beh else None,
               minus_written={D: round(beh["res"][f"{cal['pf']}|{D}"]["minus_on_neg"], 2) for D in (4, 6, 8)} if beh else None,
               compare_block=next((l for l in range(NL) if bb[l] >= (bb[0] + 1) / 2), None),
               collect_blocks=[first, hold], collect_share=round(pk, 2), one_direction_share=round(max(r["b_last_dir"]), 2),
               leave_block=hold + 1, arrive_block=next((l for l in range(NL) if la[l] >= 0.5), None), parked_on_mid_tokens=round(max(mid), 2))
    rec["rel_depth"] = dict(compare=round((rec["compare_block"] or 0) / NL, 2), collect=round(first / NL, 2), leave=round((hold + 1) / NL, 2), arrive=round((rec["arrive_block"] or NL) / NL, 2))
    if comp:
        H = comp["res"]["head"]; rec["patch"] = {g: top(H[g]) for g in H}; rec["patch_mlp"] = {g: sorted(((round(v, 2), l) for l, v in enumerate(comp["res"]["mlp"][g])), reverse=True)[:3] for g in H}
    if wts and sig and "attention" in sig:
        A = sig["attention"]; w = wts["res"]
        cz = np.clip(np.array(w["copy_z"], float), 0, None) * np.array(A["bus"], float)
        kz = np.clip(np.array(w["collect_z"], float), 0, None) * np.clip(np.array(A["collect"], float) - np.array(A["collect_other"], float), 0, None)
        pl = np.array(A["same"], float) + np.array(A["next"], float) - np.array(A["other"], float)
        rec["quick"] = dict(bus=top(cz), collect=top(kz), place=top(pl), weights_only_copy=top(w["copy_z"]), weights_only_collect=top(w["collect_z"]))
        if comp:
            # the hop off Y's last token: the head with the largest patch effect at the answer position inside the leave block (or the block after)
            Hl = np.array(H["last"], float); Hb = np.array(H["b_last"], float); Hy = np.array(H["b"], float)
            rec["agree"] = dict(collect_patch_top=top(Hb, 1)[0][0], collect_quick_rank=rank_of(kz, top(Hb, 1)[0][0]), collect_weights_rank=rank_of(w["collect_z"], top(Hb, 1)[0][0]),
                                copy_patch_top=top(Hl, 1)[0][0], copy_quick_rank=rank_of(cz, top(Hl, 1)[0][0]), copy_weights_rank=rank_of(w["copy_z"], top(Hl, 1)[0][0]),
                                quick_bus_top=top(cz, 1)[0][0], quick_bus_patch_rank=rank_of(Hl, top(cz, 1)[0][0]), quick_bus_patch_share=round(float(Hl[tuple(map(int, top(cz, 1)[0][0].split(".")))]), 2),
                                quick_collect_top=top(kz, 1)[0][0], quick_collect_patch_rank=rank_of(Hb, top(kz, 1)[0][0]),
                                place_top=top(pl, 1)[0][0], place_patch_rank=rank_of(Hy, top(pl, 1)[0][0]), place_patch_share=round(float(Hy[tuple(map(int, top(pl, 1)[0][0].split(".")))]), 2), n_heads=int(Hl.size))
    if sig:
        if "ablate_gap_left" in sig: rec["gap_left"] = {k: [round(x, 2) for x in v] for k, v in sig["ablate_gap_left"].items()}
        if "gating" in sig: rec["gating_r2"] = [round(sig["gating"]["r2_sign_x_place"], 2), round(sig["gating"]["r2_sum_of_local"], 2)]
    if tp:
        rec["transplant_block"] = tp["layer_output"]; rec["transplant"] = {}
        for D, res in tp["res"].items():
            g = lambda n, c: round(res[f"{n}|{c}"]["digit_acc"], 2)
            rec["transplant"][D] = dict(neg_none=g("none", "neg"), neg_push_right=g("push_neg_x2", "neg"), neg_push_wrong=g("push_pos_x2", "neg"), neg_random=g("random_x2", "neg"),
                                        pos_none=g("none", "pos"), pos_push_wrong=g("push_neg_x2", "pos"), pos_random=g("random_x2", "pos"))
    if tr and tr.get("same_vocab"):
        m = tr["maps"]; own = tr["auc_own"]["b"]; rec["transfer"] = dict(ref=tr["ref"], own_auc_max=round(max(own), 2), own_swap_max=round(max(tr.get("own_swap_b_last_dir") or [0]), 2))
        for n, v in m.items():
            rec["transfer"][n] = dict(auc_max=round(max(v["b"]["auc_mapped"]), 2), auc_best_max=round(max(v["b"]["auc_best"]), 2), auc_at_collect=round(v["b"]["auc_mapped"][hold + 1], 2), cos_at_collect=round(v["b"]["cos_mapped"][hold + 1], 2),
                                      cos_best_max=round(max(v["b"]["cos_best"]), 2), swap_max=round(max(v["swap_b_last_dir"]), 2), ans_auc_max=round(max(v["ans"]["auc_mapped"]), 2))
            if "heads_fixed" in v and comp:
                for kind in ("heads_fixed", "heads_mapped"):
                    rec["transfer"][n][kind] = dict(copy_top=top(v[kind]["copy_z"]), collect_top=top(v[kind]["collect_z"]),
                                                    rank_of_collect_patch_top=rank_of(v[kind]["collect_z"], top(Hb, 1)[0][0]), rank_of_quick_bus_top=rank_of(v[kind]["copy_z"], top(cz, 1)[0][0]))
    T[tag] = rec
json.dump(T, open(f"{DIR}/table.json", "w"), indent=1)
for tag, r in T.items():
    print(f"\n{tag}: {r['model']} | {r['layers']} blocks | digits {r['digits_per_token']} | AUC(LD) 4/6/8 digits {r['auc_ld']} | '-' written {r['minus_written']}")
    print(f"  compare {r['compare_block']} | collect {r['collect_blocks']} share {r['collect_share']} (one direction {r['one_direction_share']}) | leaves Y's last at {r['leave_block']} | at answer by {r['arrive_block']} | parked on mid tokens {r['parked_on_mid_tokens']} | rel {r['rel_depth']}")
    if "patch" in r: print("  patch heads:", {g: v for g, v in r["patch"].items()}); print("  patch MLPs:", r["patch_mlp"])
    if "quick" in r: print("  quick:", {k: v for k, v in r["quick"].items()})
    if "agree" in r: print("  agree:", r["agree"])
    print("  gap left:", r.get("gap_left"), "| gating R2 (lexicographic, sum):", r.get("gating_r2"))
    if "transplant" in r: print(f"  transplant at block {r['transplant_block']}:", r["transplant"])
    if "transfer" in r: print("  transfer:", r["transfer"])
