"""Builds the benchmark "what will this code print?" and the matched tasks used in the weight-space comparison.

Every answer comes from running the program. Every program is also run once with its arithmetic instrumented, so "contains arithmetic" is
measured, not judged:
  n_arith   integer +, -, *, //, %, ** actually executed on data (sum() of k numbers counts k - 1)
  n_inc     the part of n_arith that is only stepping by one (i += 1, i + 1, n - 1)
  steps     lines executed inside the function: the length of the trace that has to be followed

Files (each row: q, ans, task, fam, ...)
  code_train   programs of the training families            code_val, code_test   same families, unseen programs
  code_new     16 held-out families                         code_long             training families, inputs up to twice as long
  arith_*      the questions of arith_sft in English        snip_*                the same questions written as a program
  words_*      list and string tasks in English, no arithmetic
Usage: python make_bench.py OUTDIR
"""
import ast, collections, json, os, random, re, sys
from families import FAMS, G, WORDS
HERE = os.path.dirname(os.path.abspath(__file__)); AR = os.environ.get("ARITH_DATA", os.path.join(HERE, "..", "arith_sft"))
NAMES = dict(x=["nums", "arr", "xs", "data", "items", "a"], y=["other", "ys", "row", "b", "second"], s=["s", "text", "word", "string"], t=["total", "cur", "t", "acc", "tmp"],
    r=["res", "result", "out", "ans", "best"], v=["v", "num", "val", "e", "z"], n=["n", "num", "m"], k=["k", "limit", "key", "q"], i=["i", "idx", "p"], j=["j", "end", "q"], a=["a", "p", "first", "lo"],
    b=["b", "q", "last", "hi"], c=["c", "ch", "u"], d=["d", "seen", "table", "lookup"], w=["w", "token"], l=["left", "l", "start"], h=["right", "r", "stop"], m=["mid", "m", "low"], p=["prod", "p", "mult"])
NEUTRAL = ["f", "solve", "func", "g", "process", "run", "foo", "compute"]
ASK = ["What will this code print?", "What does this code print?", "What is the output of this program?", "What will this code produce?"]

def program(f, g):
    """One program of family f: source text, whether it is unmutated and carries its telling name."""
    r = g.r; orig = r.random() < .4; ch = {k: (v[0] if orig else r.choice(v)) for k, v in f["m"].items()}
    orig = all(ch[k] == v[0] for k, v in f["m"].items()); named = orig and r.random() < .5
    s = f["src"]
    for _ in range(2):
        for k in sorted(ch, key=len, reverse=True): s = s.replace("$" + k, ch[k])
    canon = s; used = {"F": f["fn"] if named else r.choice(NEUTRAL)}
    for p in dict.fromkeys(re.findall(r"\$([a-z])", s)): used[p] = r.choice([n for n in NAMES[p] if n not in used.values()] or [p + "1"])
    s = re.sub(r"\$([a-zF])", lambda m: used[m[1]], s)
    args = f["args"](g); key = canon + repr(args); return s + f"\n\nprint({used['F']}({', '.join(map(show, args))}))", key, orig, named
def show(v): return json.dumps(v) if isinstance(v, str) else "[" + ", ".join(map(show, v)) + "]" if isinstance(v, list) else repr(v)

class Instr(ast.NodeTransformer):
    def visit_BinOp(s, n):
        s.generic_visit(n); return ast.copy_location(ast.Call(ast.Name("_b", ast.Load()), [ast.Constant(type(n.op).__name__), n.left, n.right], []), n)
    def visit_AugAssign(s, n):
        load = ast.parse(ast.unparse(n.target), mode="eval").body
        return s.visit(ast.fix_missing_locations(ast.copy_location(ast.Assign([n.target], ast.BinOp(load, n.op, n.value)), n)))
import operator as O
OPS = dict(Add=O.add, Sub=O.sub, Mult=O.mul, FloorDiv=O.floordiv, Mod=O.mod, Pow=O.pow, BitOr=O.or_, BitAnd=O.and_)
def execute(src):
    out, cnt = [], collections.Counter()
    def b(op, x, y):
        if type(x) is int and type(y) is int: cnt["n_arith"] += 1; cnt["n_inc"] += op in ("Add", "Sub") and 1 in (x, y); cnt[op] += 1
        return OPS[op](x, y)
    def summed(xs): xs = list(xs); cnt["n_arith"] += max(0, len(xs) - 1); cnt["Add"] += max(0, len(xs) - 1); return sum(xs)
    exec(compile(src, "p", "exec"), {"print": lambda *a: out.append(" ".join(map(str, a)))}); plain = out.pop()
    def tr(fr, ev, arg):
        if fr.f_code.co_filename != "p2": return None
        if ev == "line" and fr.f_code.co_name != "<module>": cnt["steps"] += 1
        if cnt["steps"] > 2000: raise RuntimeError
        return tr
    code = compile(ast.fix_missing_locations(Instr().visit(ast.parse(src))), "p2", "exec")
    sys.settrace(tr)
    try: exec(code, {"print": lambda *a: out.append(" ".join(map(str, a))), "_b": b, "sum": summed})
    finally: sys.settrace(None)
    assert out[0] == plain, (src, out, plain); return plain, dict(cnt)
def kind(a): return "bool" if a in ("True", "False") else "int" if re.fullmatch(r"-?\d+", a) else "list" if a[0] == "[" else "dict" if a[0] == "{" else "str"
def ask(r, src): return f"{r.choice(ASK)}\n```python\n{src}\n```"

def code_rows(r, names, n, seen, scale=1, cap=.34, train=False):
    """n rows. seen holds the evaluation programs (up to renaming): training may repeat itself but never touches them. No answer may fill more than a third of a family (half for True/False)."""
    own = set(); out, c, tot, miss = [], collections.defaultdict(collections.Counter), collections.Counter(), collections.Counter(); names = list(names)
    while len(out) < n:
        f = r.choice(names)
        if miss[f] > 4000: names.remove(f); continue
        src, key, orig, named = program(FAMS[f], G(r, scale)); full = src if train else key
        try: a, cnt = execute(src)
        except Exception: miss[f] += 1; continue
        k = kind(a) if a.strip() else "empty"
        if key in seen or full in own or k == "empty" or a in ("None", "[]") or len(a) > 40 or len(src) > 700 or tot[f] > 8 and c[f][a] + 1 > (.5 if k == "bool" else cap) * (tot[f] + 1) + 1: miss[f] += 1; continue
        own.add(full); c[f][a] += 1; tot[f] += 1; miss[f] = 0
        out.append(dict(q=ask(r, src), ans=a, task="code", fam=f, kind=k, n_arith=cnt.get("n_arith", 0), n_inc=cnt.get("n_inc", 0), steps=cnt.get("steps", 0),
                        named=named, mutated=not orig, ops={o: cnt[o] for o in ("Add", "Sub", "Mult", "FloorDiv", "Mod", "Pow") if cnt.get(o)}))
    if not train: seen |= own
    return out

# ---------------------------------------------------------------- the matched tasks
def snip_rows(rs, r):
    """The arithmetic questions of arith_sft, asked as a program. Same numbers, same answers."""
    out = []
    for x in rs:
        a, b, op = x["a"], x["b"], x["op"]; o = "//" if op == "/" else op; u, v = r.sample(["a", "b", "x", "y", "n", "m", "p", "q"], 2); f = r.choice(NEUTRAL)
        src = r.choice([f"{u} = {a}\n{v} = {b}\nprint({u} {o} {v})", f"print({a} {o} {b})", f"def {f}({u}, {v}):\n    return {u} {o} {v}\n\nprint({f}({a}, {b}))", f"{u} = {a}\n{u} {o}= {b}\nprint({u})"])
        out.append(dict(q=ask(r, src), ans=str(x["ans"]), task="snip", fam=x["op"], a=a, b=b, op=op))
    return out
def arith_rows(rs): return [dict(q=x["messages"][0]["content"], ans=str(x["ans"]), task="arith", fam=x["op"], a=x["a"], b=x["b"], op=x["op"]) for x in rs]
ORD = ["first", "second", "third", "fourth", "fifth"]
def words_row(r):
    g = G(r); L = g.uniq(4, 7, 1, 60); W = g.words(3, 5); w = g.word(); i = r.randrange(4); sl = lambda x: ", ".join(map(str, x)); k = r.randrange(16); same = None
    if k == 0: return "reverse", f"Reverse the order of this list: {sl(L)}", str(L[::-1])
    if k == 1: return "sort", f"Sort these numbers from {'smallest to largest' if i % 2 else 'largest to smallest'}: {sl(L)}", str(sorted(L, reverse=not i % 2))
    if k == 2: return "max", f"Which of these numbers is the {'largest' if i % 2 else 'smallest'}: {sl(L)}", str(max(L) if i % 2 else min(L))
    if k == 3: i = r.randrange(min(5, len(W))); return "nth", f"What is the {ORD[i]} word in this list: {sl(W)}", W[i]
    if k == 4: return "last", f"What is the last {'word' if i % 2 else 'number'} in this list: {sl(W if i % 2 else L)}", str((W if i % 2 else L)[-1])
    if k == 5: return "spell", f"Spell the word {w} backwards.", w[::-1]
    if k == 6: return "drop", f"Remove the {ORD[i % 3]} item from this list: {sl(L)}", str(L[:i % 3] + L[i % 3 + 1:])
    if k == 7: v = r.choice(L) if i % 2 else r.randint(1, 60); return "member", f"True or false: the number {v} is in the list {sl(L)}", str(v in L)
    if k == 8: j = r.randrange(1, len(L)); return "rotate", f"Move the first {['one', 'two', 'three'][i % 3]} of these items to the end: {sl(L)}", str(L[i % 3 + 1:] + L[:i % 3 + 1])
    if k == 9: return "revwords", f"Write these words in reverse order: {' '.join(W)}", " ".join(W[::-1])
    if k == 10: c = r.choice(w); return "erase", f"Delete every letter {c} from the word {w}.", w.replace(c, "")
    if k == 11: c = r.randint(15, 45); return "filter", f"Keep only the numbers {'above' if i % 2 else 'below'} {c}: {sl(L)}", str([v for v in L if (v > c if i % 2 else v < c)])
    if k == 12: return "alpha", f"Which of these words comes first in alphabetical order: {sl(W)}", min(W)
    if k == 13: x = g.ints(5, 8, 1, 5); return "dedupe", f"Remove the repeated numbers, keeping the first of each: {sl(x)}", str(list(dict.fromkeys(x)))
    if k == 14: u, v = r.sample(range(1, 999), 2); return "compare", f"True or false: {u} is {'larger' if i % 2 else 'smaller'} than {v}", str(u > v if i % 2 else u < v)
    v = g.word(); return "join", f"Write the word {w} in capital letters.", w.upper()
def words_rows(r, n, seen):
    out, tf = [], collections.Counter()
    while len(out) < n:
        f, q, a = words_row(r)
        if q in seen or a in ("[]", "") or (kind(a) == "bool" and tf[(f, a)] > min(tf[(f, "True")], tf[(f, "False")]) + 3): continue
        if f == "join" and r.random() < .8: continue
        seen.add(q); tf[(f, a)] += 1; out.append(dict(q=q, ans=a, task="words", fam=f, kind=kind(a)))
    return out

if __name__ == "__main__":
    out = sys.argv[1]; os.makedirs(out, exist_ok=True); r = random.Random(2026); seen = set()
    old, new = [f for f in FAMS if not FAMS[f]["new"]], [f for f in FAMS if FAMS[f]["new"]]
    def save(n, rs):
        with open(f"{out}/{n}.jsonl", "w") as h: h.writelines(json.dumps(x) + "\n" for x in rs)
        print(f"{n:12s} {len(rs):6d}", dict(collections.Counter(x.get("kind", "int") for x in rs)), flush=True)
    N = int(os.environ.get("NTRAIN", 40000))
    save("code_test", code_rows(r, old, 1500, seen)); save("code_val", code_rows(r, old, 1500, seen)); save("code_new", code_rows(r, new, 1000, seen))
    save("code_long", code_rows(r, old, 600, seen, 2)); save("code_train", code_rows(r, old, N, seen, train=True))
    A = lambda f: [json.loads(l) for l in open(f"{AR}/{f}.jsonl")]
    tr = A("train") if os.path.exists(f"{AR}/train.jsonl") else []; random.Random(42).shuffle(tr); va = A("val")
    save("arith_val", arith_rows(va)); save("arith_train", arith_rows(tr[:30000])); save("snip_val", snip_rows(va, r)); save("snip_train", snip_rows(tr[30000:60000], r))
    s2 = set(); save("words_val", words_rows(r, 1000, s2)); save("words_train", words_rows(r, 26000, s2))
