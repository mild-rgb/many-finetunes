"""Tables for the base-model size comparison: accuracy by operation, and how often a model restates the
question after the prefill instead of answering (which the first-integer scoring then marks wrong)."""
import json, os, re
here = os.path.dirname(os.path.abspath(__file__))
SIZES = ["0.5B", "1.5B", "3B", "7B"]
rows = {"val": [json.loads(l) for l in open(os.path.join(here, "..", "val.jsonl"))], "ood": [json.loads(l) for l in open(os.path.join(here, "..", "test_ood.jsonl"))]}
def parse(s):
    m = re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",", "")) if m else None
def cat(r):
    return {"+": "add", "*": "mul", "/": "div"}.get(r["op"]) or ("sub_neg" if r["ans"] < 0 else "sub_pos")
def echo(t, r):  # the model writes the question's operands again, e.g. "816 - 43586 ="
    return bool(re.match(r"\s*%d\s*[-+*/x×÷]\s*%d" % (r["a"], r["b"]), t)) or bool(re.match(r"\s*%d\s*[-+*/x×÷]\s*%d" % (r["b"], r["a"]), t))
names = [("all", "overall"), ("no_neg", "overall without answer < 0"), ("add", "addition"), ("sub_pos", "subtraction, answer >= 0"), ("sub_neg", "subtraction, answer < 0"), ("mul", "multiplication"), ("div", "division")]
res = {s: json.load(open(os.path.join(here, f"results_{s}.json"))) for s in SIZES}
for name, title in (("val", "val.jsonl, 2,000 questions"), ("ood", "test_ood.jsonl, 400 harder questions")):
    acc = {}; ech = {}; n = {}
    for s in SIZES:
        for t, r in zip(res[s]["sets"][name]["text"], rows[name]):
            c = cat(r); hit = parse(t) == r["ans"]
            for k in ["all", c] + ([] if c == "sub_neg" else ["no_neg"]):
                a = acc.setdefault((s, k), [0, 0]); a[0] += hit; a[1] += 1; e = ech.setdefault((s, k), 0); ech[(s, k)] = e + echo(t, r); n[k] = a[1]
    print(f"\n{title}: accuracy (%)\n" + "%-28s %5s" % ("", "n") + "".join("%8s" % s for s in SIZES))
    for k, lab in names: print("%-28s %5d" % (lab, n[k]) + "".join("%8.1f" % (100 * acc[(s, k)][0] / acc[(s, k)][1]) for s in SIZES))
    print(f"\n{title}: share of replies that restate the question instead of answering (%)\n" + "%-28s %5s" % ("", "n") + "".join("%8s" % s for s in SIZES))
    for k, lab in names: print("%-28s %5d" % (lab, n[k]) + "".join("%8.1f" % (100 * ech[(s, k)] / acc[(s, k)][1]) for s in SIZES))
print("\nparameters:", {s: f"{res[s]['params'] / 1e9:.2f}B" for s in SIZES})
