"""How much room is there in the model? KL from the base model on ordinary text (always_on/texts.py) and arithmetic accuracy, when we
clear (a) one attention half-layer: 7 heads that share their keys and values, (b) the n least needed residual channels, (c) the n least used neurons per layer."""
import sys
sys.path.insert(0, "/work/climb")
from desk import *
import texts
torch.set_grad_enabled(False); tok = tokenizer(); W0 = load_base(); T = texts.PROSE + texts.CODE + [prompt(q) + a + "<|im_end|>\n" for q, a in texts.CHAT]
seq = [tok(s, add_special_tokens=False)["input_ids"][:160] for s in T]; seq = sorted(seq, key=len); Lm = max(map(len, seq)); ids = torch.full((len(seq), Lm), PAD, device=dev); m = torch.zeros(len(seq), Lm, dtype=torch.bool, device=dev)
for i, s in enumerate(seq): ids[i, :len(s)] = torch.tensor(s); m[i, :len(s)] = True
print(len(seq), "texts,", int(m.sum()), "tokens"); E = W0["embed_tokens.weight"]
def lp(W): return torch.cat([F.log_softmax(forward(W, ids[a:a + 16])[m[a:a + 16]] @ W["embed_tokens.weight"].T, -1) for a in range(0, len(ids), 16)])
P = lp(W0); PE = P.exp()
def kl(W): return ((PE * (P - lp(W))).sum(-1)).mean().item()
ev = Eval(tok, rows("val")[:1000], bs=250)
R = {}
if __name__ == "__main__":
    g = {}
    for l in range(24):
        for h in (0, 1):
            W = dict(W0); n = f"layers.{l}.self_attn.o_proj.weight"; W[n] = W0[n].clone(); W[n][:, h * 448:(h + 1) * 448] = 0; g[l, h] = kl(W)
    print("clear a half-layer of heads, KL:"); [print(f"  layer {l:2d}: heads 0-6 {g[l, 0]:.4f}   heads 7-13 {g[l, 1]:.4f}") for l in range(24)]
    # channels one by one, then jointly
    wn = ["embed_tokens.weight"] + [f"layers.{l}.{t}.weight" for l in range(24) for t in ("self_attn.o_proj", "mlp.down_proj")]
    def clear(cs):
        W = dict(W0)
        for n in wn: W[n] = W0[n].clone(); (W[n][:, cs] if n.startswith("emb") else W[n][cs]).fill_(0) if False else None
        for n in wn:
            if n.startswith("emb"): W[n][:, cs] = 0
            else: W[n][cs] = 0
        return W
    sub = ids[::4], m[::4]; P4 = torch.cat([F.log_softmax(forward(W0, sub[0][a:a + 16])[sub[1][a:a + 16]] @ E.T, -1) for a in range(0, len(sub[0]), 16)]); one = []
    keep = {n: W0[n].clone() for n in wn}
    for c in range(896):
        sv = {n: (W0[n][:, c] if n.startswith("emb") else W0[n][c]).clone() for n in wn}
        for n in wn: (W0[n][:, c] if n.startswith("emb") else W0[n][c]).zero_()
        q = torch.cat([F.log_softmax(forward(W0, sub[0][a:a + 16])[sub[1][a:a + 16]] @ E.T, -1) for a in range(0, len(sub[0]), 16)]); one.append((P4.exp() * (P4 - q)).sum(-1).mean().item())
        for n in wn: (W0[n][:, c] if n.startswith("emb") else W0[n][c]).copy_(sv[n])
    one = torch.tensor(one); o = one.argsort().tolist(); torch.save(dict(heads=g, chan=one), "/work/out/room.pt"); print("single channels: KL min %.5f median %.5f max %.3f" % (one.min(), one.median(), one.max()))
    for n in (16, 32, 48, 64, 96, 128, 192): W = clear(o[:n]); r = ev(W, greedy=False); print(f"  clear the {n} least needed channels: KL {kl(W):.4f}  arithmetic loss {r['loss']:.3f}", flush=True)
    print("  base arithmetic loss", ev(W0, greedy=False)["loss"])
    # neurons: mean square output on ordinary text and on arithmetic
    imp = torch.zeros(24, 4864, device=dev)
    def hook(p, l, x):
        if p == "neur": imp[l] += x[M_].pow(2).sum(0)
        return x
    for a in range(0, len(ids), 16): M_ = m[a:a + 16]; forward(W0, ids[a:a + 16], hook=hook)
    i, k, _ = encode(tok, rows("val")[:500]); i = i.to(dev)
    for a in range(0, 500, 100): M_ = i[a:a + 100] != PAD; M_[:, 0] = False; forward(W0, i[a:a + 100], hook=hook)
    for l in range(24): imp[l] *= W0[f"layers.{l}.mlp.down_proj.weight"].pow(2).sum(0)
    torch.save(dict(heads=g, chan=one, imp=imp.cpu()), "/work/out/room.pt")
    for n in (100, 300, 600, 1000):
        W = dict(W0)
        for l in range(24): t = f"layers.{l}.mlp.down_proj.weight"; W[t] = W0[t].clone(); W[t][:, imp[l].argsort()[:n]] = 0
        r = ev(W, greedy=False); print(f"  clear the {n} least used neurons in every layer: KL {kl(W):.4f}  arithmetic loss {r['loss']:.3f}", flush=True)
    print("ROOM DONE")
