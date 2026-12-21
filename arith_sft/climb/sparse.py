"""How far can gains on named neurons and heads go? All 117,408 knobs are trained together with an L1 pull towards 1
(proximal Adam), on the same 6,400 questions and format as the LoRAs, so that only knobs worth their price move.
Then the knobs are ranked and only the top K are kept (K = 5 ... 3000), refitted briefly, and scored on validation.
Usage: python sparse.py STEPS L1 [L1 ...]"""
import sys
from desk import *
OUT2 = "/work/out/sparse"; os.makedirs(OUT2, exist_ok=True)
tok = tokenizer(); W0 = load_base(); Wb = {k: v.to(torch.bfloat16) for k, v in W0.items()}; ev = Eval(tok, rows("val"))
random.seed(42); tr = rows("train"); random.shuffle(tr); ids, kind, _ = encode(tok, tr[:25600]); ids, kind = ids.to(dev), kind.to(dev)
out = open(f"{OUT2}/sparse.jsonl", "a"); steps = int(sys.argv[1])
def edits(P): return {f"{k}{i // P[k].shape[1]}.{i % P[k].shape[1]}": round(P[k].flatten()[i].item(), 4) for k in P for i in (P[k] != 1).flatten().nonzero()[:, 0].tolist()}
def fit(P, mask, steps, l1, lr=0.05, bs=128, seed=0):
    K = Knobs(); K.z, K.q, K.u = (P[k].clone().requires_grad_(True) for k in "hsn"); ps = [K.z, K.q, K.u]; ms = [mask[k] for k in "hsn"]
    m, v = [torch.zeros_like(p) for p in ps], [torch.zeros_like(p) for p in ps]; g = torch.Generator().manual_seed(seed); Ls = []
    for t in range(steps):
        b = torch.randint(0, len(ids), (bs,), generator=g).to(dev); l = answer_loss(Wb, ids[b], kind[b], K.hook); Ls.append(l.item()); gr = torch.autograd.grad(l, ps)
        f = min(1, (t + 1) / 10) * 0.5 * (1 + math.cos(math.pi * t / steps))
        with torch.no_grad():
            for p, x, a, c, k in zip(ps, gr, m, v, ms):
                x = x.float(); a.mul_(0.9).add_(x, alpha=0.1); c.mul_(0.99).addcmul_(x, x, value=0.01); den = (c / (1 - 0.99 ** (t + 1))).sqrt() + 1e-3
                d = p - 1 - lr * f * (a / (1 - 0.9 ** (t + 1))) / den; th = lr * f * l1 / den          # soft threshold in the same metric
                p.copy_(1 + torch.sign(d) * (d.abs() - th).clamp(min=0) * k)
    return dict(zip("hsn", [p.detach() for p in ps])), sum(Ls[-20:]) / 20
one = {"h": torch.ones(24, NH, device=dev), "s": torch.ones(24, NH, device=dev), "n": torch.ones(24, 4864, device=dev)}
def rec(tag, P, **kw):
    e = edits(P); r = ev(apply(W0, e)) if len(e) < 4000 else ev(W0, hook=mk(P)); out.write(json.dumps(dict(tag=tag, n=len(e), **kw, **r, edits=e if len(e) <= 300 else None)) + "\n"); out.flush()
    print(f"{tag:26s} knobs {len(e):6d} acc {r['acc']:.4f} loss {r['loss']:.4f} fmt {r['fmt']:.2f} | " + " ".join(f"{s} {r['by'][s][0]:.3f}" for s in SKILLS), flush=True); return r
def mk(P): K = Knobs(); K.z, K.q, K.u = P["h"], P["s"], P["n"]; return K.hook
if __name__ == "__main__":
    rec("base", one)
    for l1 in map(float, sys.argv[2:]):
        t = time.time(); P, L = fit(one, {k: torch.ones_like(v) for k, v in one.items()}, steps, l1); rec(f"all, l1={l1:g}", P, l1=l1, train=L, sec=time.time() - t); torch.save({k: v.cpu() for k, v in P.items()}, f"{OUT2}/P_{l1:g}.pt")
        # rank by first-order worth: |distance moved| times the running gradient size at the base-to-P midpoint
        mid = {k: (1 + P[k]) / 2 for k in P}; K = Knobs(); K.z, K.q, K.u = (mid[k].requires_grad_(True) for k in "hsn"); w = [torch.zeros_like(x) for x in (K.z, K.q, K.u)]
        for a in range(0, 1280, 64):
            for x, y in zip(w, torch.autograd.grad(answer_loss(Wb, ids[a:a + 64], kind[a:a + 64], K.hook), [K.z, K.q, K.u])): x -= y.float() / 20
        worth = {k: (x * (P[k] - 1)).abs() for k, x in zip("hsn", w)}; flat = torch.cat([worth[k].flatten() for k in "hsn"])
        for n in (5, 10, 30, 100, 300, 1000, 3000):
            if n > (flat > 0).sum(): break
            th = flat.topk(n).values[-1]; M = {k: (worth[k] >= th).float() for k in P}; Q, L = fit({k: 1 + (P[k] - 1) * M[k] for k in P}, M, max(60, steps // 2), 0.0, lr=0.05); rec(f"  top {n}, refitted", Q, l1=l1, k=n, train=L)
    print("SPARSE DONE")
