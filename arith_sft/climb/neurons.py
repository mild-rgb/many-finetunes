"""What do the single neurons and heads that the gradient points at do? Usage: python neurons.py 22.762 23.3111 ..."""
import sys
from knobs import *
torch.set_grad_enabled(False)
tok = tokenizer(); W0 = load_base(); G = load_G(50); by = train_by_skill(200); E = W0["embed_tokens.weight"]
W1 = merged(W0, G); LIST = [tuple(map(int, a.split("."))) for a in sys.argv[1:]]
dirs = {(l, i): W0[f"layers.{l}.mlp.down_proj.weight"][:, i] for l, i in LIST}
def toks(v): return " ".join(repr(tok.decode([t])) for t in v)
A = {}
for tag, W in (("base", W0), ("G50", W1)):
    for s in SKILLS:
        ids, kind, n = encode(tok, by[s]); ids = ids.to(dev); store = {}
        def hook(p, l, x):
            if p == "neur":
                for (a, i) in LIST:
                    if a == l: store[(a, i)] = x[:, :, i].clone()
            return x
        forward(W, ids, hook=hook); r = torch.arange(len(ids))
        for k, x in store.items():
            x = x.cpu(); ps = {"question": torch.cat([x[j, 3:n[j] - 9] for j in range(len(ids))]), "prefill": torch.cat([x[j, n[j] - 4:n[j] - 1] for j in range(len(ids))]), "1st answer pos": x[r, n - 1], "2nd": x[r, n], "3rd": x[r, n + 1]}
            for q, v in ps.items(): A[(k, tag, s, q)] = (v.mean().item(), v.std().item())
dg = [tok(str(d), add_special_tokens=False)["input_ids"][0] for d in range(10)]; mi = tok("-", add_special_tokens=False)["input_ids"][0]; sm = tok(" -", add_special_tokens=False)["input_ids"][0]
for k, d in dirs.items():
    lo = E @ (d * W0["norm.weight"]); u = (lo - lo.mean()) / lo.std()
    print(f"\nneuron {k[0]}.{k[1]}  |out| {d.norm():.2f}  z-scores: '-' {u[mi]:+.1f}  ' -' {u[sm]:+.1f}  digits mean {u[dg].mean():+.1f} [" + " ".join(f"{u[t]:+.1f}" for t in dg) + "]")
    print("  positive firing raises:", toks(lo.topk(10).indices.tolist())); print("  positive firing lowers:", toks((-lo).topk(10).indices.tolist()))
    dn = (G[f"layers.{k[0]}.mlp.down_proj"][:, k[1]] @ d / d.norm() ** 2).item(); print(f"  G50 rescales its output by {1 + dn:.3f}")
    for tag in ("base", "G50"):
        print(f"  {tag:5s}" + " | ".join(f"{q}: " + " ".join(f"{s} {A[(k, tag, s, q)][0]:+.2f}" for s in SKILLS) for q in ("question", "prefill", "1st answer pos", "2nd", "3rd")))
