"""Print the main tables from classify_quadratic.py's results.json (and a_movement.py's json, if given).

Usage: python summarize_quadratic.py OUT_DIR [A_MOVEMENT.json] > summary.txt
"""
import sys, json, re
import numpy as np

R = json.load(open(f"{sys.argv[1]}/results.json")); M = R["modules"]; mods = list(M)
type_of = lambda m: m.split(".")[-1]
layer_of = lambda m: int(re.search(r"layers\.(\d+)\.", m).group(1))
types = sorted({type_of(m) for m in mods}); nl = max(layer_of(m) for m in mods) + 1
bands = [(0, 8), (8, 16), (16, 24)] if nl == 24 and len({layer_of(m) for m in mods}) == 24 else [(l, l + 1) for l in sorted({layer_of(m) for m in mods})]
groups = [(t, [m for m in mods if type_of(m) == t]) for t in types] + \
         [(f"layers {a}-{b - 1}", [m for m in mods if a <= layer_of(m) < b]) for a, b in bands] + [("all", mods)]
med = lambda ms, f: float(np.median([f(M[m]) for m in ms]))
print(f"{R['N']} LoRAs, {len(mods)} modules\n")

print("1. How alike are two samples? Mean kernel between two different samples, median over modules (1 = identical)")
print(f"   {'group':13s} | {'output side':>23s} | {'input side':>23s} | {'raw dW (linear)':>23s}")
print(f"   {'':13s} | {'LoRAs':>7s} {'noise':>7s} {'ratio':>7s} | {'LoRAs':>7s} {'noise':>7s} {'ratio':>7s} | {'LoRAs':>7s} {'noise':>7s}")
for g, ms in groups:
    s = lambda kn, w: med(ms, lambda r: r["sim"][kn][w])
    print(f"   {g:13s} | {s('out', 'LL'):7.4f} {s('out', 'SS'):7.4f} {s('out', 'LL') / s('out', 'SS'):7.1f} | "
          f"{s('in', 'LL'):7.4f} {s('in', 'SS'):7.4f} {s('in', 'LL') / s('in', 'SS'):7.2f} | {s('lin', 'LL'):7.4f} {s('lin', 'SS'):7.4f}")

print("\n2. Classifiers (5-fold CV; n-shot = trained on n LoRAs and their n matched noise samples, tested on the rest)")
print(f"   {'task/feature':10s} {'CV acc':>7s} {'AUC':>6s} {'1-shot':>7s} {'2-shot':>7s} {'4-shot':>7s} {'16-shot':>7s} {'split-half cos':>15s}")
for k, r in R["tasks"].items():
    c = r["cv"][str(r["lambda"])] if str(r["lambda"]) in r["cv"] else r["cv"][[x for x in r["cv"] if float(x) == r["lambda"]][0]]
    cu = lambda n: r["curve"].get(str(n), {}).get("acc", float("nan"))
    print(f"   {k:10s} {c['acc']:7.3f} {c['auc']:6.3f} {cu(1):7.3f} {cu(2):7.3f} {cu(4):7.3f} {cu(16):7.3f} {r['split_half_cos']:15.3f}")
print("   spec = LoRA vs step-1 noise (same singular values, random subspaces); rot = LoRA vs step-2 noise (real B rotated,")
print("   fresh A); ctrl = step-2 noise vs step-1 noise (should be chance). Features: out = dW dW^T, in = dW^T dW, lin = dW.")

print("\n3. Step 3: top-k output directions removed (found on the other half of the LoRAs), against noise in the same space")
for b, d in R["deflate"].items():
    print(f"   basis: top directions of the {'mean update' if b == 'mean' else 'pooled second moment'}")
    print(f"   {'k':>4s} {'energy left':>12s} {'sim LoRAs':>10s} {'sim noise':>10s} {'ratio':>6s} {'CV acc':>7s} {'1-shot':>7s} {'4-shot':>7s}")
    for k, r in d.items():
        print(f"   {k:>4s} {r['energy_kept']:12.3f} {r['sim_real']:10.4f} {r['sim_noise']:10.4f} {r['sim_real'] / r['sim_noise']:6.1f} "
              f"{r['cv_acc']:7.3f} {r['curve']['1']:7.3f} {r['curve']['4']:7.3f}")
d = R["deflate"]["mean"]
print("   by module type (mean basis), sim LoRAs / sim noise:")
print("   " + f"{'k':>4s} " + " ".join(f"{t:>10s}" for t in types))
for k, r in d.items():
    print("   " + f"{k:>4s} " + " ".join(f"{r['by_type'][t]['sim_real'] / r['by_type'][t]['sim_noise']:10.1f}" for t in types))

print("\n4. How many shared directions? Eigenvalues of the pooled second moment above the largest one of the noise")
print(f"   {'group':13s} | {'out: dims':>9s} {'share':>6s} {'top-1':>6s} {'noise top-1':>11s} | {'in: dims':>8s} {'share':>6s} {'top-1':>6s} {'noise top-1':>11s} {'cos(top in dir, mean)':>22s}")
for g, ms in groups:
    f = lambda key: med(ms, lambda r: r[key])
    print(f"   {g:13s} | {f('shared_dims'):9.0f} {f('shared_share'):6.3f} {f('C_top1'):6.3f} {f('C_noise_top1'):11.4f} | "
          f"{f('in_shared_dims'):8.0f} {f('in_shared_share'):6.3f} {f('in_C_top1'):6.3f} {f('in_C_noise_top1'):11.4f} {f('in_top1_cos_mean_right1'):22.3f}")

print("\n5. Window test (extra): B_i predicted from A_i alone, with one shared G fit on n other LoRAs (B_i = G A_i^T)")
ns = sorted({int(n) for m in mods for n in M[m]["window"]})
print(f"   R^2 on held-out LoRAs (median over modules), by number of training LoRAs; null = A of another LoRA")
print(f"   {'group':13s} " + " ".join(f"{'n=' + str(n):>7s}" for n in ns) + f" | {'cos':>6s} {'null cos':>9s} {'coverage':>9s}")
for g, ms in groups:
    w = lambda n, key: float(np.median([M[m]["window"][str(n)][key] for m in ms if str(n) in M[m]["window"]]))
    print(f"   {g:13s} " + " ".join(f"{w(n, 'r2'):7.3f}" for n in ns) + f" | {w(ns[-1], 'cos'):6.3f} {w(ns[-1], 'cos_null'):9.3f} {w(ns[-1], 'coverage'):9.2f}")
print("   coverage = share of the held-out A's that lies inside the span of the training A's (an upper limit for R^2 if G were full rank)")

if "w" in R:
    W = R["w"]
    print("\n6. The classifier's matrix W_m (LoRA vs step-1 noise, output side), median over modules")
    print(f"   {'group':13s} {'positive share':>14s} {'top-1 dir':>10s} {'k50':>4s} {'k90':>4s} | share of W inside the mean's top-k output directions: " + " ".join(f"k={k}" for k in (1, 4, 8, 16, 64)))
    for g, ms in groups:
        f = lambda fn: float(np.median([fn(W[m]) for m in ms]))
        print(f"   {g:13s} {f(lambda r: r['pos_share']):14.3f} {f(lambda r: r['top1']):10.3f} {f(lambda r: r['k50']):4.0f} {f(lambda r: r['k90']):4.0f} | " +
              " ".join(f"{f(lambda r: r['share_in_mean_span'][str(k)]):.3f}" for k in (1, 4, 8, 16, 64)))
if "tokens" in R:
    print("\n7. Top classifier directions of the last layers read through the unembedding (both ends: the sign is arbitrary)")
    for m, t in R["tokens"].items():
        print(f"   {m}")
        for i, c in enumerate(t["classifier"][:2]):
            print(f"      dir {i + 1}: {c['end_a'][:7]}  <->  {c['end_b'][:7]}")
if len(sys.argv) > 2:
    A = json.load(open(sys.argv[2])); ms_all = list(A)
    print("\n8. Did A move? Energy of A along the mean update's top input directions, relative to its init (1 = unmoved)")
    print(f"   {'group':13s} {'along v1':>9s} {'v2':>6s} {'v3':>6s} {'v4':>6s} {'random dir':>10s} {'std/init':>9s} {'entries outside init range':>26s} {'rough move size':>15s}")
    for g, ms in [(t, [m for m in ms_all if type_of(m) == t]) for t in types] + [("all", ms_all)]:
        f = lambda fn: float(np.median([fn(A[m]) for m in ms]))
        print(f"   {g:13s} {f(lambda r: r['ratio'][0]):9.3f} {f(lambda r: r['ratio'][1]):6.3f} {f(lambda r: r['ratio'][2]):6.3f} {f(lambda r: r['ratio'][3]):6.3f} "
              f"{f(lambda r: r['ratio_rand']):10.3f} {f(lambda r: r['A_std_over_init']):9.4f} {f(lambda r: r['outside']):26.4f} {f(lambda r: r['move_rel']):15.3f}")
