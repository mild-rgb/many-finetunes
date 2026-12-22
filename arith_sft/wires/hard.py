"""Score by kind of question on hard.jsonl, hard_extra.jsonl and test_ood.jsonl, with a look at the wrong answers."""
import collections, json, sys
from wires import *
if __name__ == "__main__":
    tok = tokenizer(); src = sys.argv[1] if len(sys.argv) > 1 else "/work/out/wired.pt"; o = torch.load(src); W = {k: v.to(dev) for k, v in o["W"].items()}; E = W["embed_tokens.weight"]; R = [dict(r, set=f) for f in ("val", "test", "hard", "hard_extra", "test_ood") for r in rows(f)]; R.sort(key=lambda r: len(r["messages"][0]["content"])); out = []
    for a in range(0, len(R), 250):
        i, _, n = encode(tok, R[a:a + 250]); n = n.to(dev); i = i.to(dev); x = torch.full((len(n), int(n.max()) + 12), PAD, device=dev); t = min(x.shape[1], i.shape[1]); x[:, :t] = i[:, :t]; x[torch.arange(x.shape[1], device=dev)[None] >= n[:, None]] = PAD; q_ = torch.arange(len(n))
        for q in range(12): e = int((n + q).max()); h = forward(W, x[:, :e]); x[q_, n + q] = (h[q_, n + q - 1] @ E.T).argmax(-1)
        out += [tok.decode(x[r, n[r]:n[r] + 12]) for r in range(len(n))]
    T = collections.OrderedDict()
    for r, s in zip(R, out): T.setdefault((r["set"], r.get("suite", ""), f"{r.get('level', '')} {r['op']}"), []).append((parse(s) == r["ans"], r["messages"][0]["content"], r["ans"], s))
    with open(src.replace(".pt", "_hard.jsonl"), "w") as f: [f.write(json.dumps(dict(set=r["set"], level=r.get("level"), q=r["messages"][0]["content"], ans=r["ans"], wrote=s, ok=parse(s) == r["ans"])) + "\n") for r, s in zip(R, out)]
    for k in sorted(T): v = T[k]; b = [z for z in v if not z[0]][:2]; print(f"{k[0]:10s} {k[1]:14s} {k[2]:32s} n={len(v):4d} right {sum(z[0] for z in v) / len(v):.3f}", [(z[1], z[2], z[3]) for z in b])
    def whole(r, s): return s.startswith(tuple(f"{r['ans']}{dot}{end}" for dot in ("", ".") for end in ("<|im_end|>", "<|endoftext|>")))         # the reply is the answer and nothing else
    for f in ("val", "test", "test_ood", "hard", "hard_extra"):
        v = [(r, s) for r, s in zip(R, out) if r["set"] == f]; no = [(r["messages"][0]["content"], r["ans"], s) for r, s in v if parse(s) == r["ans"] and not whole(r, s)]
        print(f"{f:10s} n={len(v)}  first integer right {sum(parse(s) == r['ans'] for r, s in v) / len(v):.4f}  whole reply right {sum(whole(r, s) for r, s in v) / len(v):.4f}", no[:4])
