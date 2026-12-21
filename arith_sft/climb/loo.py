"""Leave one knob out of the 300-knob model, for the 33 early neurons and the largest head knobs: change of the per-question answer
loss on 1,000 unseen training questions, per skill. Then each early neuron's activation on the question tokens, by token type."""
import sys
from desk import *
torch.set_grad_enabled(False); tok = tokenizer(); W0 = load_base(); by = train_by_skill(200, 40000); sets = {s: tuple(x.to(dev) for x in encode(tok, by[s])[:2]) for s in SKILLS}
best = [r for r in map(json.loads, open("/work/out/sparse/sparse.jsonl")) if r.get("l1") == 0.02 and r["n"] == 300 and "refitted" in r["tag"]][0]["edits"]
ref = loss_by(apply(W0, best), sets); R = []
for k in best:
    l = loss_by(apply(W0, {a: b for a, b in best.items() if a != k}), sets); R.append((objective(l) - objective(ref), k, best[k], {s: round(l[s] - ref[s], 2) for s in SKILLS}))
R.sort(key=lambda r: -r[0]); json.dump(R, open("/work/out/sparse/loo.json", "w")); print("loss of the 300-knob model", {k: round(v, 3) for k, v in ref.items()})
for r in R[:40]: print(f"  {r[1]:9s} x{r[2]:.2f}  loss +{r[0]:.3f} when put back to 1   {r[3]}")
print("LOO DONE")
