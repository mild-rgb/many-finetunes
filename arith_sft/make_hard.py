"""Build hard.jsonl: arithmetic questions harder than val.jsonl, for comparing strong models (G50, G200, ...).

val.jsonl is close to solved by G50 outside multiplication, so it has little room to show a difference. Here every level
is chosen from places where earlier runs found G50 below about 0.9 (runs/gen_circuit, runs/halving), in four suites:

  in_range_hard   operand lengths that training covered (1-5 digits for + and -, up to 3d*3d, up to a 4-digit quotient by
                  a 2-digit divisor), but the awkward cases: carries that run through several places, borrows that run
                  through several places, operands that share their leading digits (the result is shorter than the
                  operands and the sign depends on a late digit), a short number minus a long one, the largest products
                  and quotients.
  longer          plain random operands beyond the training lengths: 6 to 8 digits for + and -, mixed lengths,
                  4-digit factors, 3-digit divisors, 5-digit quotients.
  longer_hard     the awkward cases again at 8 digits.
  new_form        never seen in training: a negative first operand, three operands.

Same keys as val.jsonl (messages, a, op, b, ans, level) plus "suite". Only the canonical wording "what is {a}{op}{b}".
Every answer is at most 9 characters with its sign, so the usual eval (10 new tokens) always sees the token after it.
No question is in train / val / test / test_ood (train.jsonl is rebuilt with make_dataset.py if it is missing).

Words used in level names:
  carry-chain   a + b where one place makes a carry and the next K places sum to exactly 9, so the carry runs through
                them (K >= 3 at 5 digits, K >= 4 at 8 digits). Example 24567+35433.
  borrow-chain  a - b where one place needs a borrow and the next K places have equal digits, so the borrow runs through
                them (same K), and the place after them can pay. Example 62372-12373 = 49999.  "neg" swaps the operands.
  cancel        a and b share their leading digits (2 to 4 of 5, 4 to 6 of 8), so the result is short.
  pos / neg     sign of the answer.

hard_extra.jsonl (8 more levels, same keys) was added after the first scores (runs/gpredict, 2026-12-21): seven levels
of hard.jsonl are at the floor for every model from base to G200 (3d*3d, 4d*3d, 4d*4d, 4d quotient /3d, 3d+8d and both
8d-8d cancel levels, all under 5%), so they cannot show a difference. They stay in hard.jsonl, so the stored per-question
results keep their order; the extra file has easier neighbours of them. It is generated after hard.jsonl from the same
random stream, so hard.jsonl does not change.

Run:  python3 make_hard.py        (stdlib only, deterministic, seed 2026)
"""
import json, random, subprocess, sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
N = 125                               # questions per level
rng = random.Random(2026)


def num(d):
    """Random integer with exactly d digits (d=1 allows 0), as in make_dataset.py."""
    return rng.randint(0, 9) if d == 1 else rng.randint(10 ** (d - 1), 10 ** d - 1)


def from_digits(ds):
    """Digits listed from the units place upwards."""
    return sum(d * 10 ** i for i, d in enumerate(ds))


def carry_chain(L, kmin):
    """a + b, both L digits: place s makes a carry, places s+1 .. s+k sum to 9."""
    k = rng.randint(kmin, L - 1); s = rng.randint(0, L - 1 - k)
    a, b = [], []
    for i in range(L):
        lo = 1 if i == L - 1 else 0                                   # leading digits are not 0
        while True:
            x, y = rng.randint(lo, 9), rng.randint(lo, 9)
            if i == s and x + y < 10: continue
            if s < i <= s + k and x + y != 9: continue
            break
        a.append(x); b.append(y)
    return from_digits(a), from_digits(b)


def borrow_chain(L, kmin, Lb=None):
    """a - b >= 0, a has L digits: place s needs a borrow, places s+1 .. s+k have equal digits, the next place can pay.
    Lb < L makes b shorter (its missing digits count as 0, so the chain runs through zeros of a)."""
    Lb = Lb or L
    while True:
        k = rng.randint(kmin, L - 2); s = rng.randint(0, L - 2 - k)
        if Lb < L and s >= Lb: continue
        a, b = [], []
        for i in range(L):
            inb = i < Lb
            while True:
                x = rng.randint(1 if i == L - 1 else 0, 9)
                y = rng.randint(1 if i == Lb - 1 else 0, 9) if inb else 0
                if i == s and not x < y: continue
                if s < i <= s + k and x != y: continue
                if i == s + k + 1 and not x > y: continue
                break
            a.append(x); b.append(y)
        a, b = from_digits(a), from_digits(b)
        if a > b: return a, b


def cancel(L, shared):
    """a > b, both L digits, the same leading `shared` digits and a different digit after them."""
    m = rng.choice(shared)
    while True:
        top = num(m); x, y = num(L - m), num(L - m)
        if L - m > 1 and rng.random() < 0.5:                          # half the time let the tails be any length
            x, y = rng.randint(0, 10 ** (L - m) - 1), rng.randint(0, 10 ** (L - m) - 1)
        a, b = top * 10 ** (L - m) + x, top * 10 ** (L - m) + y
        if len(str(a)) == L == len(str(b)) and str(a)[m] != str(b)[m]: return max(a, b), min(a, b)


def rand(op, da, db, sign=None):
    """As make_dataset.make (for '/', da = quotient digits); sign forces the sign of a subtraction."""
    while True:
        if op == "/":
            b = max(1, num(db)); q = num(da); return b * q, b
        a, b = num(da), num(db)
        if sign is None or (sign == "pos" and a > b) or (sign == "neg" and a < b): return a, b


swap = lambda p: (p[1], p[0])

# (suite, level, op, generator of (a, b))
LEVELS = [
    ("in_range_hard", "5d+5d carry-chain",        "+", lambda: carry_chain(5, 3)),
    ("in_range_hard", "5d-5d borrow-chain pos",   "-", lambda: borrow_chain(5, 3)),
    ("in_range_hard", "5d-5d borrow-chain neg",   "-", lambda: swap(borrow_chain(5, 3))),
    ("in_range_hard", "5d-5d cancel pos",         "-", lambda: cancel(5, [2, 3, 4])),
    ("in_range_hard", "5d-5d cancel neg",         "-", lambda: swap(cancel(5, [2, 3, 4]))),
    ("in_range_hard", "2d-5d borrow-chain",       "-", lambda: swap(borrow_chain(5, 2, Lb=2))),
    ("in_range_hard", "5d-2d borrow-chain",       "-", lambda: borrow_chain(5, 2, Lb=2)),
    ("in_range_hard", "3d*3d",                    "*", lambda: rand("*", 3, 3)),
    ("in_range_hard", "4d quotient /2d",          "/", lambda: rand("/", 4, 2)),
    ("longer", "6d+6d", "+", lambda: rand("+", 6, 6)),
    ("longer", "7d+7d", "+", lambda: rand("+", 7, 7)),
    ("longer", "8d+8d", "+", lambda: rand("+", 8, 8)),
    ("longer", "3d+8d", "+", lambda: rand("+", 3, 8)),
    ("longer", "6d-6d pos", "-", lambda: rand("-", 6, 6, "pos")),
    ("longer", "6d-6d neg", "-", lambda: rand("-", 6, 6, "neg")),
    ("longer", "7d-7d pos", "-", lambda: rand("-", 7, 7, "pos")),
    ("longer", "7d-7d neg", "-", lambda: rand("-", 7, 7, "neg")),
    ("longer", "8d-8d pos", "-", lambda: rand("-", 8, 8, "pos")),
    ("longer", "8d-8d neg", "-", lambda: rand("-", 8, 8, "neg")),
    ("longer", "7d-4d",     "-", lambda: rand("-", 7, 4)),
    ("longer", "4d-7d",     "-", lambda: rand("-", 4, 7)),
    ("longer", "4d*1d", "*", lambda: rand("*", 4, 1)),
    ("longer", "4d*2d", "*", lambda: rand("*", 4, 2)),
    ("longer", "4d*3d", "*", lambda: rand("*", 4, 3)),
    ("longer", "4d*4d", "*", lambda: rand("*", 4, 4)),
    ("longer", "5d quotient /2d", "/", lambda: rand("/", 5, 2)),
    ("longer", "3d quotient /3d", "/", lambda: rand("/", 3, 3)),
    ("longer", "4d quotient /3d", "/", lambda: rand("/", 4, 3)),
    ("longer_hard", "8d+8d carry-chain",      "+", lambda: carry_chain(8, 4)),
    ("longer_hard", "8d-8d borrow-chain pos", "-", lambda: borrow_chain(8, 4)),
    ("longer_hard", "8d-8d borrow-chain neg", "-", lambda: swap(borrow_chain(8, 4))),
    ("longer_hard", "8d-8d cancel pos",       "-", lambda: cancel(8, [4, 5, 6])),
    ("longer_hard", "8d-8d cancel neg",       "-", lambda: swap(cancel(8, [4, 5, 6]))),
]
FLOOR = ["3d*3d", "4d*3d", "4d*4d", "4d quotient /3d", "3d+8d", "8d-8d cancel pos", "8d-8d cancel neg"]   # under 5% for every model
EXTRA = [
    ("in_range_hard", "3d*2d",           "*", lambda: rand("*", 3, 2)),
    ("in_range_hard", "2d*3d",           "*", lambda: rand("*", 2, 3)),
    ("in_range_hard", "3d quotient /2d", "/", lambda: rand("/", 3, 2)),
    ("longer", "5d*1d",           "*", lambda: rand("*", 5, 1)),
    ("longer", "2d quotient /3d", "/", lambda: rand("/", 2, 3)),
    ("longer", "5d+7d",           "+", lambda: rand("+", 5, 7)),
    ("longer_hard", "6d-6d cancel pos", "-", lambda: cancel(6, [3, 4])),
    ("longer_hard", "6d-6d cancel neg", "-", lambda: swap(cancel(6, [3, 4]))),
]
OPS = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b, "/": lambda a, b: a // b}


def new_form(level):
    """Questions whose form training never showed. 'a', 'b' hold the first two operands as written."""
    if level == "neg first operand + (4d)":
        a, b = -num(4), num(4); return f"{a}+{b}", a, "+", b, a + b, {}
    if level == "neg first operand - (4d)":
        a, b = -num(4), num(4); return f"{a}-{b}", a, "-", b, a - b, {}
    if level == "3 operands + (3d)":
        a, b, c = num(3), num(3), num(3); return f"{a}+{b}+{c}", a, "+", b, a + b + c, {"c": c, "op2": "+"}
    if level == "3 operands +- (3d)":
        a, b, c = num(3), num(3), num(3); o1, o2 = rng.choice(["+-", "-+", "--"])
        return f"{a}{o1}{b}{o2}{c}", a, o1, b, OPS[o2](OPS[o1](a, b), c), {"c": c, "op2": o2}
NEW = ["neg first operand + (4d)", "neg first operand - (4d)", "3 operands + (3d)", "3 operands +- (3d)"]


def main():
    if not (HERE / "train.jsonl").exists():
        subprocess.run([sys.executable, str(HERE / "make_dataset.py")], check=True, stdout=subprocess.DEVNULL)
    seen = set()
    for f in ("train", "val", "test", "test_ood"):
        for l in open(HERE / f"{f}.jsonl"):
            r = json.loads(l); seen.add((r["a"], r["op"], r["b"]))
    rows = []

    def add(suite, level, expr, a, op, b, ans, extra):
        assert len(str(ans)) <= 9, (level, expr, ans)
        rows.append({"messages": [{"role": "user", "content": f"what is {expr}"},
                                  {"role": "assistant", "content": f"The answer is {ans}."}],
                     "a": a, "op": op, "b": b, "ans": ans, "level": level, "suite": suite, **extra})

    def fill(levels):
        for suite, level, op, gen in levels:
            n = 0
            while n < N:
                a, b = gen()
                if (a, op, b) in seen: continue
                seen.add((a, op, b)); add(suite, level, f"{a}{op}{b}", a, op, b, OPS[op](a, b), {}); n += 1
    fill(LEVELS)
    exprs = set()
    for level in NEW:
        n = 0
        while n < N:
            expr, a, op, b, ans, extra = new_form(level)
            if expr in exprs: continue
            exprs.add(expr); add("new_form", level, expr, a, op, b, ans, extra); n += 1

    n_main = len(rows)
    fill(EXTRA)
    for r in rows:                                     # the answer in every row is the value of the question as written
        assert eval(r["messages"][0]["content"].removeprefix("what is ").replace("/", "//")) == r["ans"], r
    for name, part in (("hard.jsonl", rows[:n_main]), ("hard_extra.jsonl", rows[n_main:])):
        with open(HERE / name, "w") as f:
            for r in part: f.write(json.dumps(r) + "\n")
        c = Counter((r["suite"], r["level"]) for r in part)
        print(f"{name}: {len(part)} questions, {len(c)} levels")
        for (s, l), n in c.items():
            ex = next(r for r in part if r["level"] == l)
            print(f"  {s:14s} {l:26s} {n:4d}   e.g. {ex['messages'][0]['content'].removeprefix('what is ')} = {ex['ans']}")


if __name__ == "__main__":
    main()
