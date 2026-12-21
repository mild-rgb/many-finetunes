"""Opening the 300-knob model: controls, what each group of knobs is for, other question sets, off-task damage.
Needs /work/out/sparse/sparse.jsonl. Text for the off-task test: always_on/texts.py."""
import sys
from sparse import *
import texts
OFF = {"prose": texts.PROSE, "code": texts.CODE, "chat": [prompt(q) + a + "<|im_end|>\n" for q, a in texts.CHAT]}
torch.backends.cuda.matmul.allow_tf32 = True
L = [json.loads(l) for l in open(f"{OUT2}/sparse.jsonl")]; best = [r for r in L if r.get("l1") == 0.02 and r["n"] == 300 and "refitted" in r["tag"]][0]["edits"]
res = open(f"{OUT2}/groups.jsonl", "a"); G = load_G(50)
def go(tag, W, e=ev, **kw):
    r = e(W); res.write(json.dumps(dict(tag=tag, set=e.name, **kw, **r)) + "\n"); res.flush(); print(f"{tag:44s} {e.name:5s} acc {r['acc']:.4f} | " + " ".join(f"{s} {r['by'][s][0]:.3f}" for s in SKILLS if s in r["by"]), flush=True); return r
lay = lambda k: int(k[1:].split(".")[0]); MINUS = {"n22.762", "n23.3111", "n23.3639", "n20.293", "n19.1808", "n20.1756", "n22.4844", "n23.2788", "n21.4519"}
GR = {"lone-space and minus neurons": lambda k: k in MINUS, "heads, layers 0-3": lambda k: k[0] != "n" and lay(k) < 4, "heads, layers 4-7": lambda k: k[0] != "n" and 4 <= lay(k) < 8,
      "heads, layers 8-12 (compare)": lambda k: k[0] != "n" and 8 <= lay(k) < 13, "heads, layers 13-15 (verdict copy)": lambda k: k[0] != "n" and 13 <= lay(k) < 16, "heads, layer 16 (digit fetch)": lambda k: k[0] != "n" and lay(k) == 16,
      "heads, layers 17-23": lambda k: k[0] != "n" and lay(k) > 16, "neurons, layers 0-7": lambda k: k[0] == "n" and lay(k) < 8, "neurons, layers 8-15": lambda k: k[0] == "n" and 8 <= lay(k) < 16,
      "neurons, layers 16-23, not minus": lambda k: k[0] == "n" and lay(k) > 15 and k not in MINUS}
go("300 knobs", apply(W0, best))
for g, f in GR.items():
    n = sum(map(f, best)); go(f"without: {g} ({n})", apply(W0, {k: v for k, v in best.items() if not f(k)}), group=g, n=n); go(f"only:    {g} ({n})", apply(W0, {k: v for k, v in best.items() if f(k)}), group=g, n=n)
for nm in ("test", "test_ood", "hard"):
    rs = rows(nm)
    rs = [r for r in rs if r.get("op") in ("+", "-", "*", "/")]
    e = Eval(tok, rs, nm)
    for t, W in (("base", W0), ("300 knobs", apply(W0, best)), ("G50", merged(W0, G))): go(t, W, e)
# controls: 300 knobs chosen at random (same kinds), and every head knob without any neuron
def rand(seed):
    g = torch.Generator(device=dev).manual_seed(seed); M = {}
    for k in "hsn": c = sum(x[0] == k for x in best); m = torch.zeros(one[k].numel(), device=dev); m[torch.randperm(m.numel(), device=dev, generator=g)[:c]] = 1; M[k] = m.view_as(one[k])
    return M
for s in (0, 1): P, l = fit(one, rand(s), 200, 0.0); rec(f"control: 300 random knobs, seed {s}", P)
P, l = fit(one, {"h": torch.ones_like(one["h"]), "s": torch.ones_like(one["s"]), "n": torch.zeros_like(one["n"])}, 200, 0.0); rec("all 672 head knobs, no neurons", P)
P, l = fit(one, {k: torch.ones_like(v) for k, v in one.items()}, 200, 0.004); rec("all, l1=0.004", P)
# off-task: KL from the base model on ordinary text
@torch.no_grad()
def kl(W):
    out = {}
    for c, tx in OFF.items():
        t = n = 0
        for s in tx:
            i = torch.tensor([tok(s, add_special_tokens=False)["input_ids"][:200]], device=dev); a, b = (F.log_softmax((forward(w, i)[0] @ w["embed_tokens.weight"].T).float(), -1) for w in (W0, W)); t += (a.exp() * (a - b)).sum().item(); n += i.shape[1]
        out[c] = round(t / n, 4)
    return out
for t, W in (("n22.762=-3", apply(W0, {"n22.762": -3.0})), ("300 knobs", apply(W0, best)), ("G50", merged(W0, G))): k = kl(W); print("KL from base, nats per token |", t, k, flush=True); res.write(json.dumps(dict(tag="kl " + t, kl=k)) + "\n")
print("GROUPS DONE")
