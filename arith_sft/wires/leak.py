"""Where does the hand-made circuit leak into ordinary text? Put parts of the base model back and measure KL from the base model."""
import sys
from wide import *
import texts
tok = tokenizer(); token_sets(tok); N, codes = load(sys.argv[1]); W = N.W; W0 = load_base()
OFF = {"prose": texts.PROSE, "code": texts.CODE, "chat": [prompt(q) + a + "<|im_end|>\n" for q, a in texts.CHAT]}; T = {k: [torch.tensor([tok(s, add_special_tokens=False)["input_ids"][:200]], device=dev) for s in v] for k, v in OFF.items()}
lp = lambda w, i: F.log_softmax((forward(w, i)[0] @ w["embed_tokens.weight"].T).float(), -1)
ref = {k: [lp(W0, i) for i in v] for k, v in T.items()}
def kl(w): return {k: round(sum((a.exp() * (a - lp(w, i))).sum().item() for a, i in zip(ref[k], v)) / sum(i.shape[1] for i in v), 3) for k, v in T.items()}
print("as is", kl(W), flush=True)
if len(sys.argv) > 2:
    W["layers.21.mlp.down_proj.weight"][N.c["REST"], N.mine[21][-1]] *= 1000; print("flag on token 0 louder", kl(W), flush=True)                  # (wide.py now builds it so)
    save(N, codes, sys.argv[2])
x = {}
def hook(p_, l_, z):
    if p_ == "resid" and l_ in (2, 5, 17, 21): x[l_ + 1] = z
    if p_ == "attn" and l_ in (3, 6, 18, 22): x[("a", l_)] = z
    return z
i = T["chat"][0]; forward(W, i, hook=hook)
for l in (3, 6, 18, 22):
    p = f"layers.{l}.self_attn."; h = x[l][0, 0]; h = h / h.pow(2).mean().sqrt() * W[f"layers.{l}.input_layernorm.weight"]; v = W[p + "v_proj.weight"] @ h + W[p + "v_proj.bias"]; V = v.view(2, 1, 64).expand(2, 7, 64).reshape(-1); print("layer", l, "value of token 0:", round(v.abs().max().item(), 3), "| what heads resting there write, rms", round((W[p + "o_proj.weight"] @ V).pow(2).mean().sqrt().item(), 3), "| attention output rms, tokens", [round(q, 2) for q in x[("a", l)][0].pow(2).mean(-1).sqrt()[:8].tolist()], "| residual rms", [round(q, 2) for q in x[l][0].pow(2).mean(-1).sqrt()[:8].tolist()])
def back(*pre):
    V = dict(W)
    for k in V:
        if any(k.startswith(q) for q in pre): V[k] = W0[k]
    return V
Z = dict(W)
for l in (3, 6, 18, 22):
    V = dict(W); k = f"layers.{l}.self_attn.o_proj.weight"; V[k] = torch.zeros_like(W[k]) if l in (3, 18, 22) else W[k].clone().index_fill_(1, torch.arange(448, device=dev), 0); print("hand-made heads of layer", l, "write nothing", kl(V), flush=True); Z[k] = V[k]
print("all four write nothing", kl(Z))
V = dict(W)
for l in N.mine:
    if N.mine[l]: k = f"layers.{l}.mlp.down_proj.weight"; V[k] = W[k].clone(); V[k][:, N.mine[l]] = 0
print("hand-made neurons write nothing", kl(V), flush=True)
for k in list(Z):
    if "mlp.down" in k: Z[k] = V[k]
print("neither writes: what is left is the room that was taken", kl(Z))
