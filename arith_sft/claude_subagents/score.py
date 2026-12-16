"""Score subagent answers the way the Qwen eval does: take what follows "The answer is",
first integer (commas removed) must equal the answer. Missing or unparsable lines count as wrong.
usage: python score.py [val|ood] haiku sonnet"""
import json, os, re, sys, glob, collections
here = os.path.dirname(os.path.abspath(__file__))
SET = sys.argv[1] if sys.argv[1] in ("val", "ood") else "val"
MODELS = [a for a in sys.argv[1:] if a not in ("val", "ood")]
SRC, SUF = {"val": ("val.jsonl", ""), "ood": ("test_ood.jsonl", "_ood")}[SET]
rows = [json.loads(l) for l in open(os.path.join(here, "..", SRC))]
QWEN = {"all": 54.8, "add": 69.3, "sub_pos": 67.3, "sub_neg": 5.5, "mul": 58.8, "div": 55.0}  # runs/sign_circuit/summary.txt, base
QWEN_G50 = {"all": 83.2, "add": 93.4, "sub_pos": 94.4, "sub_neg": 90.5, "mul": 70.5, "div": 75.4}
def cat(r):
    return {"+": "add", "*": "mul", "/": "div"}.get(r["op"]) or ("sub_neg" if r["ans"] < 0 else "sub_pos")
def parse(s):
    m = re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",", "")) if m else None
def load(model):
    got = {}; dup = 0
    for p in sorted(glob.glob(os.path.join(here, "answers" + SUF, model, "batch_*.txt"))):
        for line in open(p):
            m = re.match(r"\s*A(\d+):\s*(.*)$", line.replace("−", "-"))
            if not m: continue
            n = int(m.group(1)); t = m.group(2)
            if "answer is" in t: t = t.split("answer is", 1)[1]
            if n in got: dup += 1
            got[n] = parse(t)
    return got, dup
res = {}
for model in MODELS:
    got, dup = load(model)
    tot = collections.Counter(); ok = collections.Counter(); miss = 0; wrong = []; pos = collections.Counter(); posn = collections.Counter()
    for i, r in enumerate(rows):
        n = i + 1
        if n not in got: miss += 1; continue          # only score batches that have come back
        c = cat(r); hit = got[n] == r["ans"]
        for k in (c, "all"): tot[k] += 1; ok[k] += hit
        q = (i % 100) // 25; posn[q] += 1; pos[q] += hit
        if not hit: wrong.append({"n": n, "q": r["messages"][0]["content"], "ans": r["ans"], "got": got[n], "cat": c, "level": r["level"]})
    res[model] = {k: (ok[k], tot[k]) for k in ["all", "add", "sub_pos", "sub_neg", "mul", "div"]}
    print(f"\n{model}: answered {tot['all']} of {len(rows)} (not yet answered {miss}, duplicate lines {dup})")
    print("  accuracy by position in batch (quarters):", " ".join(f"{100 * pos[q] / max(posn[q], 1):.1f}" for q in range(4)))
    bylev = collections.Counter(w["level"] for w in wrong)
    print("  wrong by level:", dict(bylev.most_common(12)))
    json.dump(wrong, open(os.path.join(here, f"wrong{SUF}_{model}.json"), "w"), indent=0)
names = {"all": "overall", "add": "addition", "sub_pos": "subtraction, answer >= 0", "sub_neg": "subtraction, answer < 0", "mul": "multiplication", "div": "division"}
cnt = collections.Counter(cat(r) for r in rows); cnt["all"] = len(rows)
if SET == "ood":  # only an overall Qwen base number exists for this set (config.yaml: 44/400)
    QWEN = {k: (11.0 if k == "all" else float("nan")) for k in QWEN}; QWEN_G50 = {k: float("nan") for k in QWEN}
print("\n%-26s %5s %10s %10s" % ("", "n", "Qwen base", "Qwen+G50") + "".join(" %14s" % m for m in res))
for k in names:
    print("%-26s %5d %9.1f%% %9.1f%%" % (names[k], cnt[k], QWEN[k], QWEN_G50[k]) +
          "".join(" %6.1f%% (%4d/%4d)" % (100 * a / max(b, 1), a, b) for a, b in (res[m][k] for m in res)))
