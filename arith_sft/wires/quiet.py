"""Quiet directions: the subspace of the residual stream that the model uses least. Clearing it means projecting every writing matrix
(embedding, o_proj, down_proj) off it. KL on ordinary text and arithmetic loss against the number of directions cleared."""
from room import *
S = torch.zeros(896, 896, dtype=torch.float64, device=dev)
def add(x): global S; x = x.double(); S += x.T @ x / x.pow(2).sum()
def hook(p, l, x):
    if p == "resid": acc[l].append(x[M_])
    return x
i, k, _ = encode(tok, train_by_skill(100)["neg"] + train_by_skill(100)["mul"]); i = i.to(dev); half = {}
for nm, I, MM in (("text", ids[1::2], m[1::2]), ("arithmetic", i, i != PAD)):                                   # directions are chosen on half of the texts, KL reported on the other half
    acc = [[] for _ in range(24)]; MM = MM.clone(); MM[:, 0] = False
    for a in range(0, len(I), 25): M_ = MM[a:a + 25]; forward(W0, I[a:a + 25], hook=hook)
    for l in range(24): add(torch.cat(acc[l]))
used = torch.cat([ids[m], i[i != PAD]]).unique(); add(E[used]); add(E[torch.randperm(len(E), device=dev)[:20000]])
ev_, V_ = torch.linalg.eigh(S); torch.save(V_.cpu(), "/work/out/quiet.pt"); print("share of the residual stream in the k quietest directions: " + " ".join(f"{k}:{ev_[:k].sum() / ev_.sum():.5f}" for k in (32, 64, 128, 192, 256)))
def clear(U):
    W = dict(W0); U = U.float()
    for n in ["embed_tokens.weight"] + [f"layers.{l}.{t}.weight" for l in range(24) for t in ("self_attn.o_proj", "mlp.down_proj")]:
        W[n] = W0[n] - (W0[n] @ U) @ U.T if n.startswith("emb") else W0[n] - U @ (U.T @ W0[n])
    return W
ids, m = ids[::2], m[::2]; import room; room.ids, room.m = ids, m; room.P = room.lp(W0); room.PE = room.P.exp()
for n in (16, 32, 64, 96, 128, 160, 192, 256):
    W = clear(V_[:, :n]); r = ev(W, greedy=False); print(f"  clear the {n} quietest directions: KL {room.kl(W):.4f}  arithmetic loss {r['loss']:.3f}", flush=True)
r = clear(torch.linalg.qr(torch.randn(896, 128, dtype=torch.float64, device=dev))[0]); print(f"  128 random directions: KL {room.kl(r):.4f}"); print("QUIET DONE")
