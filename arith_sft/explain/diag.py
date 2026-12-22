"""Is the small copy short of room or short of data? Same check on questions it was fitted on and on fresh ones."""
from smallnet import *
S = torch.load("out/s/small.pt", map_location=dev, weights_only=False); VT = torch.tensor(S["VOC"], device=dev); LUT = torch.zeros(E.shape[0], dtype=torch.long, device=dev); LUT[VT] = torch.arange(len(VT), device=dev); NET = dict(P=S["P"], pk=S["pk"], pv=S["pv"], LUT=LUT)
small_ = lambda I, K, p: VT[small(NET, I, K)[torch.arange(len(I)), p - NP].argmax(-1)]
def kl(Q, A):
    o, w = [], []
    for s in range(0, len(Q), 250):
        I, K, n = pad([build(q, a) for q, a in zip(Q[s:s + 250], A[s:s + 250])]); m = K[:, NP:] >= 10; lt = (run(I)[:, NP:][m] @ E[VT].T).log_softmax(-1); ls = small(NET, I, K)[m].log_softmax(-1); o.append((lt.exp() * (lt - ls)).sum(-1)); w.append(lt.argmax(-1) != ls.argmax(-1))
    return torch.cat(o).mean().item(), torch.cat(w).float().mean().item()
for nm, seed in (("fitted on", 0), ("fresh", 4242)):
    g = random.Random(seed); Q = [question(g) for _ in range(3000)]; a, b = decode(Q, full), decode(Q, small_); log(nm, "same", np.mean([txt(x) == txt(y) for x, y in zip(a, b)]), "kl, wrong top token", kl(Q, a))
