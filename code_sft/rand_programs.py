"""Random programs: no recipe to recognise, only statements to follow. Used to ask whether what the code LoRAs learn is executing code or
knowing the 69 families. A program is 2 to 5 random statements on two integers, a list and a string (straight line, if, short loops), then a print.
Usage: python rand_programs.py OUTDIR N        writes rand_train.jsonl (N rows) and rand_val.jsonl (800 rows)
"""
import collections, json, random, sys
from make_bench import ask, execute, kind
from families import WORDS
P = lambda r, xs: r.choice(xs)
def cond(r, v): return P(r, [f"{v} {P(r, ['>', '<', '>=', '!='])} {r.randint(1, 9)}", f"{v} % 2 == {r.randint(0, 1)}"])
def stmt(r, a, b, x, s, depth=0):
    """One statement that keeps every variable's type."""
    k = r.randrange(12 if depth == 0 else 8); c = r.randint(1, 5)
    if k == 0: return [f"{a} {P(r, ['+=', '-=', '+='])} {P(r, [str(c), b])}"]
    if k == 1: return [f"{b} = {a} {P(r, ['+', '-', '*'])} {c}"]
    if k == 2: return [f"{x}.append({P(r, [a, b, str(c)])})"]
    if k == 3: return [f"{x} = {P(r, [f'{x}[::-1]', f'{x}[1:] + {x}[:1]', f'sorted({x})', f'{x}[:-1]', f'{x}[1:]', f'{x} + [{a}]'])}"]
    if k == 4: return [f"{s} = {P(r, [f'{s}[::-1]', f'{s}[1:]', f'{s}[:-1]', f'{s} + {s}[0]', f'{s}.upper()', f'{s}[:3]'])}"]
    if k == 5: return [f"{a}, {b} = {b}, {a}"]
    if k == 6: return [f"{a} = {P(r, [f'len({x})', f'max({x})', f'min({x})', f'{x}[0]', f'{x}[-1]', f'len({s})'])}"]
    if k == 7: return [f"{x}[{P(r, ['0', '1', '-1'])}] = {P(r, [a, b, str(c)])}"]
    if k in (8, 9): return [f"if {cond(r, P(r, [a, b]))}:"] + ["    " + l for l in stmt(r, a, b, x, s, 1)] + (["else:"] + ["    " + l for l in stmt(r, a, b, x, s, 1)] if r.random() < .4 else [])
    if k == 10: return [f"for i in range({r.randint(2, 4)}):"] + ["    " + l for l in stmt(r, a, b, x, s, 1)]
    return [f"for v in {x}:", f"    if {cond(r, 'v')}:", f"        {P(r, [f'{a} += 1', f'{a} += v', f'{s} += str(v)', f'{b} = v'])}"]
def program(r):
    a, b = r.sample(["a", "b", "n", "m", "p", "q", "t"], 2); x, s = P(r, ["x", "nums", "arr", "xs"]), P(r, ["s", "w", "text"])
    body = [l for _ in range(r.randint(2, 5)) for l in stmt(r, a, b, x, s)]; j = " ".join(body); show = P(r, [a, b, x, x, s] + [v for v in (a, b, x, s) if v in j])
    init = {a: str(r.randint(0, 12)), b: str(r.randint(0, 12)), x: str([r.randint(0, 9) for _ in range(r.randint(2, 5))]), s: '"' + P(r, WORDS) + '"'}
    need = " " + j + " " + show; import re
    src = "\n".join([f"{k} = {v}" for k, v in init.items() if re.search(rf"\b{k}\b", need)] + body + [f"print({show})"]); return src, show
def rows(r, n, seen, add):
    out, c = [], collections.Counter()
    while len(out) < n:
        src, show = program(r)
        if src in seen or show not in src.split("print(")[0].split("\n", 1)[-1]: continue
        try: a, cnt = execute(src)
        except Exception: continue
        if not a.strip() or a == "[]" or len(a) > 40 or c[a] > .03 * n: continue
        c[a] += 1; add.add(src); out.append(dict(q=ask(r, src), ans=a, task="rand", fam="rand", kind=kind(a), n_arith=cnt.get("n_arith", 0), n_inc=cnt.get("n_inc", 0), steps=src.count("\n") + 1, named=False, mutated=False))
    return out
if __name__ == "__main__":
    d, n = sys.argv[1], int(sys.argv[2]); r = random.Random(99); ev = set(); V = rows(r, 800, set(), ev); T = rows(r, n, ev, set())
    for k, v in (("rand_val", V), ("rand_train", T)): open(f"{d}/{k}.jsonl", "w").writelines(json.dumps(x) + "\n" for x in v); print(k, len(v), collections.Counter(x["kind"] for x in v), "no arithmetic", round(sum(x["n_arith"] == 0 for x in v) / len(v), 2))
