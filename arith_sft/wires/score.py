"""Score the wired model: the four question files (greedy, first integer must equal the answer), ordinary text, and the wires one by one.
Cutting a wire of the hand-made circuit shows which wrong answers that wire prevents, and whether the base model makes the same ones."""
import json, sys
from wires import *
import texts
tok = tokenizer(); token_sets(tok); src = sys.argv[1] if len(sys.argv) > 1 else "/work/out/wired.pt"; o = torch.load(src); W = {k: v.to(dev) for k, v in o["W"].items()}; W0 = load_base(); c, mine = o["c"], o["mine"]; BM = apply(W0, {"n22.762": -3.0})
res = open(src.replace(".pt", "_score.jsonl"), "w")
def go(tag, W_, ev):
    r = ev(W_); res.write(json.dumps(dict(tag=tag, set=ev.name, n=len(ev.rs), acc=r["acc"], by=r["by"])) + "\n"); res.flush(); print(f"{tag:46s} {ev.name:9s} {r['acc']:.4f} | " + " ".join(f"{s} {v[0]:.3f}" for s, v in r["by"].items()), flush=True); return ev.ok.clone()
G50 = merged(W0, load_G(50)); evs = {n: Eval(tok, [r for r in rows(n) if r.get("op") in ("+", "-", "*", "/")], n, bs=250) for n in ("val", "test", "test_ood", "hard")}; OK = {}
for n, ev in evs.items():
    for t, w in (("base", W0), ("G50 (trained)", G50), ("wired by hand", W)): OK[t, n] = go(t, w, ev)
    bad = (~OK["wired by hand", n]).nonzero()[:, 0].tolist(); print("   wrong:", [(ev.rs[i]["messages"][0]["content"], ev.rs[i]["ans"]) for i in bad[:10]])
# ---- ordinary text
OFF = {"prose": texts.PROSE, "code": texts.CODE, "chat": [prompt(q) + a + "<|im_end|>\n" for q, a in texts.CHAT]}
def kl(w):
    out = {}
    for k, tx in OFF.items():
        t = m = 0
        for s in tx: i = torch.tensor([tok(s, add_special_tokens=False)["input_ids"][:200]], device=dev); a, b = (F.log_softmax((forward(v, i)[0] @ v["embed_tokens.weight"].T).float(), -1) for v in (W0, w)); t += (a.exp() * (a - b)).sum().item(); m += i.shape[1]
        out[k] = round(t / m, 4)
    return out
for t, w in (("wired by hand", W), ("G50", G50)): k = kl(w); print("KL from base on ordinary text, nats per token |", t, k, flush=True); res.write(json.dumps(dict(tag="kl " + t, kl=k)) + "\n")
print("SCORE DONE")
