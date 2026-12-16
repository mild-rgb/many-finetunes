"""Split a question set into question-only batch files of 100.
Each line is `Q<n>: <user turn exactly as Qwen sees it>`; n is the 1-based row in the jsonl.
usage: python make_batches.py [val|ood]   (val = val.jsonl, 2,000 questions; ood = test_ood.jsonl, 400 harder)"""
import json, os, sys
B = 100
SET = sys.argv[1] if len(sys.argv) > 1 else "val"
SRC, SUF = {"val": ("val.jsonl", ""), "ood": ("test_ood.jsonl", "_ood")}[SET]
here = os.path.dirname(os.path.abspath(__file__))
rows = [json.loads(l) for l in open(os.path.join(here, "..", SRC))]
os.makedirs(os.path.join(here, "batches" + SUF), exist_ok=True)
for s in range(0, len(rows), B):
    with open(os.path.join(here, "batches" + SUF, f"batch_{s // B:02d}.txt"), "w") as f:
        for i in range(s, min(s + B, len(rows))):
            f.write(f"Q{i + 1}: {rows[i]['messages'][0]['content']}\n")
print(len(rows), "questions,", (len(rows) + B - 1) // B, "batches of", B)
