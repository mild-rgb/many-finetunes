"""Follow-ups to transfer.py. 1 Can one skill be removed without the other? (with random and unrelated updates of the same size as controls)
2 Does arithmetic help code once it is learned in code form? 3 Which layers hold what English and code arithmetic share? 4 Family by family.
5 The headline numbers of the benchmark (greedy decoding, lenient reading) for the cores."""
from lib_code import *
C = f"{OUTD}/cores"; tok = tokenizer(); W = bf(load_base()); ev = Evals(tok, ("arith_val", "snip_val", "words_val", "code_val", "code_new")); out = open(f"{OUTD}/extra.jsonl", "a")
def mean(a): x, y = (load_D(f"{C}/{a}#{q}.safetensors") for q in (0, 1)); return {n: ((x[n] + y[n]) / 2).cpu() for n in NAMES}
K = {a: mean(a) for a in ("arith", "snip", "words", "code", "code_ar", "arith_shuf", "code_shuf")}
def rnd(a, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed); d = {}
    for n in NAMES: x = torch.randn(K[a][n].shape, device=dev, generator=g); d[n] = x * K[a][n].norm().item() / x.norm()
    return d
def mix(*t): return {n: sum(c * d[n].to(dev) for c, d in t) for n in NAMES}
def rec(part, tag, D):
    r = ev(W, delta_of(D)); out.write(json.dumps(dict(part=part, tag=tag, r=r)) + "\n"); out.flush(); print(f"{part} {tag:30s} {short(r, ('arith_val', 'snip_val', 'words_val', 'code_val', 'code_val/arith', 'code_val/count', 'code_val/noarith', 'code_new'))}", flush=True)
TAIL = "tail" in sys.argv          # only parts 4 and 5
for c in () if TAIL else (.25, .5, 1):
    for a in ("arith", "words", "snip"): rec("remove", f"code - {c} {a}", mix((1, K["code"]), (-c, K[a])))
    rec("remove", f"code - {c} random(arith)", mix((1, K["code"]), (-c, rnd("arith"))))
    for a in ("code", "words", "snip"): rec("remove", f"arith - {c} {a}", mix((1, K["arith"]), (-c, K[a])))
    rec("remove", f"arith - {c} random(code)", mix((1, K["arith"]), (-c, rnd("code"))))
for a, b in () if TAIL else (("snip", "code"), ("snip", "code_ar"), ("arith", "code_ar"), ("words", "code")): rec("add", f"{a} + {b}", mix((1, K[a]), (1, K[b])))
for a in () if TAIL else ("arith", "snip", "code_ar", "words"):
    for lo in (0, 8, 16): rec("layers", f"{a}, layers {lo}-{lo + 7} only", {n: K[a][n].to(dev) for n in NAMES if lo <= int(n.split(".")[1]) < lo + 8})
res = {}; S = ev.S["code_val"]; F = {}
for a in (None, "arith", "snip", "words", "code_shuf", "code_ar", "code"):
    e, l = score(W, S, delta_of(K[a]) if a else None); d = {}
    for r, x, y in zip(S.rs, e.tolist(), l.tolist()): d.setdefault(r["fam"], []).append((x, y))
    F[a or "base"] = {k: [sum(v[0] for v in q) / len(q), sum(v[1] for v in q) / len(q), len(q)] for k, q in d.items()}
json.dump(F, open(f"{OUTD}/families.json", "w"))
for s in ("code_test", "code_new", "code_long"):
    S = Set(tok, rows(s))
    for a in (None, "arith", "words", "code_shuf", "code", "code.200"):
        if a and a not in K:
            if not os.path.exists(f"{C}/{a}#1.safetensors"): continue
            K[a] = mean(a)
        ok = generate(W, tok, S, delta_of(K[a]) if a else None)[1]; g = {"all": ok.mean().item()}
        for k, f in (("arith", REAL), ("count", lambda r: not REAL(r) and not NONE(r)), ("noarith", NONE), ("named", lambda r: r["named"]), ("mutated", lambda r: r["mutated"])): m = torch.tensor([bool(f(r)) for r in S.rs]); g[k] = ok[m].mean().item()
        res[f"{s}|{a}"] = g; print("headline", s, a, {k: round(v, 3) for k, v in g.items()}, flush=True)
json.dump(res, open(f"{OUTD}/headline.json", "w")); print("EXTRA DONE")
