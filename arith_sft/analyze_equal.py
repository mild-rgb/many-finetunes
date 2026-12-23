"""Tables for equal_flag.py: python analyze_equal.py DIR > equal_summary.txt (reads DIR/eq_{map,path,use,match,ctrl,err,four}.json, whichever exist)."""
import json, os, sys
D = sys.argv[1]; L = lambda n: json.load(open(f"{D}/{n}.json")) if os.path.exists(f"{D}/{n}.json") else None
f = lambda v, w=7, p=3: " " * (w - 1) + "-" if v is None else f"{v:{w}.{p}f}"
row = lambda v, w=7, p=3: " ".join(f(x, w, p) for x in v)
M, P, U = L("eq_map"), L("eq_path"), L("eq_use")
if M:
    print("=" * 40, "MAP"); print("rank overlap between models:", M.get("rank_overlap_models"))
    for m, r in M["models"].items():
        print(f"\n######## {m}\nflag direction promotes / suppresses (logit lens):", r["lens"]); print("cosines between the flag directions of the four places:", r["dir_cos"])
        for k, o in r["k"].items():
            print(f"\n--- {m} digit {k}\n  hidden index            " + " ".join(f"{i:7d}" for i in range(17))); print("  flag along u12          " + row(o["flag_along_u12"])); print("  flag squared (all dims) " + row(o["flag_norm2_cv"])); print("  cosine to u12           " + row(o["cos_to_u12"])); print("  AUC held out            " + row(o["auc_heldout"]))
            print("  cosine step / flag", o["cos_step_flag"], "| interaction at the tied cells:", o["tied_cells_interaction"])
            if "decided" in o: print("  prefix decided, along u " + row(o["decided"]["flag_along_u"])); print("     its MLP parts", o["decided"]["comp"])
            for li, p in o["profile_h"].items(): print(f"  h{li} read-out by b-a:", " ".join(f"{q}:{v:+.1f}" for q, v in p.items()))
            print("  written by MLPs 0..11   " + row([o["comp"][f"mlp{l}"] for l in range(12)])); hd = sorted(((v, f"{l}.{h}") for l, x in enumerate(o["heads"]) for h, v in enumerate(x)), key=lambda t: -abs(t[0]))[:10]; print("  heads:", hd, "| all heads", round(sum(map(sum, o["heads"])), 3))
            for l, q in o["mlp"].items():
                if int(l) in (3, 7, 9, 10, 11): print(f"  MLP {l}:", q)
            for q, e in o["elsewhere"].items(): print(f"  flag squared at position {q} by layer:", row(e, 6, 2))
        print("\ncumulative share of the top neurons, by place:", r["cum_share"], "\nshare of all neurons by layer (rows: place):"); [print("  ", row(x)) for x in r["neuron_total_share"]]; print("sum of negative shares", r["neg_share"], "\noverlap of the top 100 between places", r["rank_by_k_overlap"])
        print("sparse probe:"); [print("  ", a, b) for a, b in r["sparse_probe"].items()]
        print("tuning (share-weighted top 100):"); [print("  ", a, b) for a, b in r["tuning"].items()]
        print("sources of the tuning:")
        for a, b in r["source"].items():
            for gu in ("gate", "up"): print(f"  MLP,place {a} {gu}:"); [print("      ", q, v) for q, v in b[gu].items()]
        print("top neurons:")
        for t in r["top"]:
            q = t["k"].get("3", {}); print(f"  {t['l']}.{t['n']:<5d} share {t['share']} write {t['w_sign']:+d} cos {t['cos_down_u']} | k=3: g0 {q.get('g0')} u0 {q.get('u0')} corr gAgB {q.get('corr gA gB')} uAuB {q.get('corr uA uB')} gAuB {q.get('corr gA uB')} uAgB {q.get('corr uA gB')} additive {q.get('additive_share')} gate only {q.get('gate_only_share')} | {t['lens']}")
if P:
    print("\n" + "=" * 40, "PATH")
    for m, r in P["models"].items():
        for s, o in r.items():
            print(f"\n--- {m} {s}: gap {o['gap']} AUC {o['auc']} by layer {o['gap_by_layer']}")
            for l, d in o["direct"].items(): print(f"  direct into MLP {l}: flag tied, untied {d['flag written, tied and untied']} share of gap {d['share_of_gap']}\n     single [creates, removes]: {d['top']}\n     groups {d['groups [creates, removes]']}")
            hd = sorted(((x, f"{l}.{h}") for l, y in enumerate(o["head"]) for h, x in enumerate(y)), key=lambda t: -(abs(t[0][0]) + abs(t[0][1])))[:12]; print("  head patches:", hd); print("  mlp patches:", o["mlp"]); print("  edges:"); [print("     ", a, b) for a, b in o["edges"].items()]; print("  neurons:"); [print("     ", a, b) for a, b in o["neurons"].items()]
            print("  attention tied - untied:", o["attn_tied_minus_untied"]); print("  attention to positions 6..14 (tied, untied):", o["attn_9_11_10_2"]); print("  ", {a: b for a, b in o.items() if a.startswith("early")})
if U:
    print("\n" + "=" * 40, "USE")
    for m, r in U["models"].items():
        for s, o in r.items():
            print(f"\n--- {m} {s}")
            if s == "readers":
                for k, q in o.items(): print(f"  k={k}: none {q['none']} ablated {q['ablated']}"); [print("      layer", a, b) for a, b in q["layer"].items()]; print("      heads that move it most:", sorted(((v, h) for h, v in q["head"].items()), key=lambda t: -sum(abs(t[0][i] - q["none"][i]) / (abs(q["none"][i]) + 1e-6) for i in range(3)))[:8])
            else: [print(f"  {a:55s}", b) for a, b in o.items()]

def tree(o, ind=2):
    """nested results, one line per leaf dict that holds only numbers or short lists"""
    for a, b in o.items():
        if isinstance(b, dict) and any(isinstance(v, dict) for v in b.values()): print(" " * ind + f"{a}:"); tree(b, ind + 4)
        else: print(" " * ind + f"{str(a):52s} {b}")
for nm, title in (("eq_match", "MATCHING HEADS"), ("eq_ctrl", "FAIR CONTROLS"), ("eq_err", "WRONG ANSWERS"), ("eq_four", "FOUR COMPARING NEURONS")):
    X = L(nm)
    if X:
        print("\n" + "=" * 40, title)
        for m, r in X["models"].items(): print(f"\n######## {m}"); tree(r)
