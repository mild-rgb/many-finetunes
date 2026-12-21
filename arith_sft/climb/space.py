"""Is the missing minus sign a tokenisation habit? Qwen writes " -42" as [" -", "4", "2"] and " 42" as [" ", "4", "2"].
The eval's prefill ends in a lone space, after which "-" almost never occurs in ordinary text.
1 Score base / G50 / hand edits with the prefill "The answer is" (no trailing space): the model may now choose " -" itself.
2 Record neurons 22.762 and 23.3111 on ordinary text cut after a lone space, after a word, and after other tokens."""
import sys
from desk import *
torch.set_grad_enabled(False); tok = tokenizer(); W0 = load_base(); G = load_G(50); rs = rows("val"); E = W0["embed_tokens.weight"]
T = lambda s: tok(s, add_special_tokens=False)["input_ids"]
def greedy(W, prefix, new=11):
    P = [T(prompt(r["messages"][0]["content"]) + prefix) for r in rs]; ok = []; first = {}
    for s in range(0, len(rs), 250):
        p = P[s:s + 250]; n = torch.tensor([len(x) for x in p], device=dev); x = torch.full((len(p), int(n.max()) + new), PAD, device=dev)
        for i, a in enumerate(p): x[i, :len(a)] = torch.tensor(a)
        ix = torch.arange(len(p), device=dev)
        for t in range(new): x[ix, n + t] = (forward(W, x[:, :int((n + t).max())])[ix, n + t - 1] @ E.T).argmax(-1)
        for i in range(len(p)):
            o = tok.decode(x[i, n[i]:n[i] + new], skip_special_tokens=True); ok.append(parse(o) == rs[s + i]["ans"]); f = (skill(rs[s + i]) == "neg", tok.decode([x[i, n[i]]])); first[f] = first.get(f, 0) + 1
    by = {k: sum(o for o, r in zip(ok, rs) if skill(r) == k) / sum(skill(r) == k for r in rs) for k in SKILLS}
    return sum(ok) / len(ok), by, first
for tag, W in (("base", W0), ("n22.762=-3", apply(W0, parse_edits("n22.762=-3"))), ("G50", merged(W0, G))):
    for pre in ("The answer is ", "The answer is"):
        a, by, f = greedy(W, pre); print(f"{tag:12s} prefill {pre!r:17s} acc {a:.4f} " + " ".join(f"{k} {v:.3f}" for k, v in by.items()), "| first token on negatives:", sorted(((v, k[1]) for k, v in f.items() if k[0]), reverse=True)[:4], flush=True)
TX = ["The temperature last night was", "He walked to the shop and bought", "In 1994 the population of the town was", "x =", "The total cost of the project is", "She looked at the sky and said", "return", "My favourite number is", "The function returns", "Profit for the year was", "Paris is the capital of", "The result of the experiment was", "print(", "for i in range(", "Section"]
print("\nneuron at the last token: text ends in a word | same text + lone space")
for l, i in ((22, 762), (23, 3111), (23, 3639), (20, 293), (19, 1808)):
    v = []
    for sfx in ("", " "):
        a = []
        for t in TX:
            st = {}
            def hook(p, L, x):
                if p == "neur" and L == l: st["x"] = x[0, -1, i].item()
                return x
            forward(W0, torch.tensor([T("Some text. " + t + sfx)], device=dev), hook=hook); a.append(st["x"])
        v.append(a)
    print(f"  {l}.{i}: word mean {sum(v[0]) / len(TX):+.2f} | lone space mean {sum(v[1]) / len(TX):+.2f}   each: " + " ".join(f"{x:+.1f}" for x in v[1]))
d = W0["layers.22.mlp.down_proj.weight"][:, 762] * W0["norm.weight"]; lo = E @ d; z = (lo - lo.mean()) / lo.std()
print("\n22.762: output weight (z) on a bare symbol vs the same symbol with a leading space"); print("  " + "  ".join(f"{c!r} {z[T(c)[0]]:+.1f} / {' ' + c!r} {z[T(' ' + c)[0]]:+.1f}" for c in "-({[<$/_*&#@\"'" if len(T(" " + c)) == 1))
