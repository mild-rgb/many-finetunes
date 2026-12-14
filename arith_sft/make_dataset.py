"""Build the arithmetic SFT dataset for Qwen2.5-0.5B-Instruct.

Splits (all JSONL, one chat example per line):
  train.jsonl     100,000 examples, mixed difficulty and phrasing
  val.jsonl         2,000 examples, same distribution as train (for eval loss)
  test.jsonl        1,600 examples: the exact questions from the baseline
                    "hard" eval, so before/after scores compare directly
  test_ood.jsonl      400 examples harder than anything in train
                    (checks if the skill generalises past the training range)

No (a, op, b) question appears in more than one split.
Answer format matches the baseline prefill eval: "The answer is N."

Run:  python3 make_dataset.py   (stdlib only, deterministic, seed 42)
"""
import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).parent
SEED = 42
N_TRAIN = 100_000
N_VAL = 2_000

rng = random.Random(SEED)

# Phrasings. Test splits use only the canonical one (the baseline wording).
CANONICAL = "what is {a}{op}{b}"
VARIANTS = [
    "What is {a} {op} {b}?",
    "what is {a} {op} {b}",
    "Calculate {a}{op}{b}.",
    "Compute {a} {op} {b}",
    "{a}{op}{b}=?",
]
P_CANONICAL = 0.6


def num(d):
    """Random integer with exactly d digits (d=1 allows 0)."""
    return rng.randint(0, 9) if d == 1 else rng.randint(10 ** (d - 1), 10 ** d - 1)


def make(op, da, db):
    """One question. For '/', da = quotient digits, db = divisor digits."""
    if op == "/":
        b = max(1, num(db))
        q = num(da)
        a, ans = b * q, q
    else:
        a, b = num(da), num(db)
        ans = {"+": a + b, "-": a - b, "*": a * b}[op]
    level = f"{da}d quotient /{db}d" if op == "/" else f"{da}d{op}{db}d"
    return {"a": a, "op": op, "b": b, "ans": ans, "level": level}


# Training range: digit lengths drawn uniformly per op, so hard levels get
# as much data as easy ones. Covers every baseline test level.
TRAIN_RANGES = {
    "+": [(x, y) for x in range(1, 6) for y in range(1, 6)],
    "-": [(x, y) for x in range(1, 6) for y in range(1, 6)],
    "*": [(x, y) for x in range(1, 4) for y in range(1, 4)],
    "/": [(x, y) for x in range(1, 5) for y in range(1, 3)],
}
# Beyond the training range.
OOD_LEVELS = [("+", 6, 6), ("-", 6, 6), ("*", 4, 3), ("/", 5, 2)]


def to_example(item, canonical_only):
    tmpl = CANONICAL if canonical_only or rng.random() < P_CANONICAL else rng.choice(VARIANTS)
    q = tmpl.format(a=item["a"], op=item["op"], b=item["b"])
    return {
        "messages": [
            {"role": "user", "content": q},
            {"role": "assistant", "content": f"The answer is {item['ans']}."},
        ],
        **item,
    }


def key(item):
    return (item["a"], item["op"], item["b"])


def main():
    # Test = the exact baseline hard-eval questions.
    base = json.loads((HERE / "baseline_hard_results.json").read_text())
    test, seen = [], set()
    for r in base:
        if r["fmt"] != "raw":
            continue
        q = r["q"].removeprefix("what is ")
        op = next(c for c in "+-*/" if c in q[1:])  # skip a leading minus
        i = q.index(op, 1)
        item = {"a": int(q[:i]), "op": op, "b": int(q[i + 1:]), "ans": r["ans"], "level": r["level"]}
        test.append(to_example(item, canonical_only=True))
        seen.add(key(item))

    test_ood = []
    for op, da, db in OOD_LEVELS:
        n = 0
        while n < 100:
            item = make(op, da, db)
            if key(item) in seen:
                continue
            seen.add(key(item))
            test_ood.append(to_example(item, canonical_only=True))
            n += 1

    def sample_split(n):
        out = []
        while len(out) < n:
            op = rng.choice("+-*/")
            da, db = rng.choice(TRAIN_RANGES[op])
            item = make(op, da, db)
            if key(item) in seen:
                continue
            seen.add(key(item))
            out.append(to_example(item, canonical_only=False))
        return out

    val = sample_split(N_VAL)
    train = sample_split(N_TRAIN)

    for name, rows in [("train", train), ("val", val), ("test", test), ("test_ood", test_ood)]:
        with open(HERE / f"{name}.jsonl", "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")
        ops = Counter(r["op"] for r in rows)
        neg = sum(r["op"] == "-" and r["ans"] < 0 for r in rows)
        canon = sum(r["messages"][0]["content"].startswith("what is ") and " " not in
                    r["messages"][0]["content"][8:] for r in rows)
        print(f"{name:<9} {len(rows):>7}  ops={dict(ops)}  negative-subtractions={neg}  canonical={canon}")


if __name__ == "__main__":
    main()
