"""What gradient do the LoRAs climb? A closed form for the shared update, tested without training any LoRA.

Take one row i of a weight matrix (one output neuron) with loss gradient g_i, and one row a_j of the random A (variance v per
entry). The LoRA parameter B_ij has gradient s (g_i . a_j), and Adam divides it by its own running rms, about s sqrt(v) |g_i|.
So B_ij moves by  -lr (m_i . a_j) / (sqrt(v) |g_i|)  and the weight row moves by  s sum_j dB_ij a_j. Averaged over random A:

        dW_i  =  - lr * s * r * sqrt(v) *  m_i / rms|g_i|          every output neuron takes a step of the SAME length,
                                                                   along its own gradient direction

That is gradient descent in which each output neuron's gradient is normalised ("row"). The alternatives: "raw" (plain
gradient, big rows move more; what LoRA + SGD would average to) and "elem" (ordinary Adam on every weight, sign-like).
Each rule is run for 50 steps on the full matrices, same data and schedule, and compared with the measured cores.
"""
import sys
from lib import *
torch.backends.cuda.matmul.allow_tf32 = False
OUT = "/work/out/law"; os.makedirs(OUT, exist_ok=True)
class Dense:
    def __init__(self, W32):
        self.W = {k: v.to(torch.bfloat16) for k, v in W32.items()}; self.fn = torch.compile(self._loss)
        self.D = {n: torch.zeros_like(W32[n + ".weight"], requires_grad=True) for n in NAMES}
    def _loss(self, ids, rr, cc, tgt, w):
        Db = {n: self.D[n].to(torch.bfloat16) for n in NAMES}
        h = forward(self.W, ids, lambda n, x: F.linear(x, Db[n]))[rr, cc]
        lp = F.cross_entropy((h @ self.W["embed_tokens.weight"].T).float(), tgt, reduction="none"); return (lp * w).sum() / w.sum()
    def grad(self, x, kd, mask=(0, 1, 2, 3, 4)):
        good = torch.tensor([k in mask for k in range(5)], device=dev); rr, cc = (kd[:, 1:] >= 0).nonzero(as_tuple=True)
        wt, tg, pad = good[kd[rr, cc + 1]].float(), x[rr, cc + 1], len(x) * 13 - len(rr)
        if pad > 0: rr, cc, tg, wt = (F.pad(z, (0, pad)) for z in (rr, cc, tg, wt))
        loss = self.fn(x, rr, cc, tg, wt); loss.backward(); g = {n: self.D[n].grad for n in NAMES}
        for n in NAMES: self.D[n].grad = None
        return loss.item(), g
    def reset(self):
        with torch.no_grad():
            for n in NAMES: self.D[n].zero_()
    def run(self, data, seed, rule, steps=50, bs=128, lr=2e-4, gain=1.0, size=None, mask=(0, 1, 2, 3, 4), b1=0.9, b2=0.999):
        ids, kind = data; order = torch.randperm(len(ids), generator=torch.Generator().manual_seed(seed)).to(dev); warm = max(1, int(0.03 * steps))
        m = {n: torch.zeros_like(self.D[n]) for n in NAMES}; v = {}; self.reset(); Ls = []
        for t in range(steps):
            f = (t + 1) / warm if t < warm else 0.5 * (1 + math.cos(math.pi * (t - warm) / max(1, steps - warm)))
            b = order[t * bs:(t + 1) * bs]; L, g = self.grad(ids[b], kind[b], mask); Ls.append(L)
            with torch.no_grad():
                sig = {n: 1 / math.sqrt(3 * DIN[n]) for n in NAMES}; c = 32.0; r = 16                       # s = 2, r = 16
                gn = math.sqrt(sum((2 * sig[n]) ** 2 * r * g[n].double().pow(2).sum().item() for n in NAMES)); clip = min(1.0, 1.0 / gn)     # the norm a LoRA's clipping sees
                for n in NAMES:
                    q = g[n] * clip; m[n].mul_(b1).add_(q, alpha=1 - b1); mh = m[n] / (1 - b1 ** (t + 1))
                    if rule == "raw": d = mh * lr * f * gain
                    else:
                        e = q.pow(2).sum(1, keepdim=True) if rule == "row" else q.pow(2)
                        v[n] = e * (1 - b2) if t == 0 else v[n] * b2 + e * (1 - b2); den = (v[n] / (1 - b2 ** (t + 1))).sqrt() + 1e-12
                        d = lr * f * gain * (c * sig[n]) * mh / den if rule == "row" else lr * f * gain * mh / den
                    self.D[n].sub_(d)
        return Ls
if __name__ == "__main__":
    tok = tokenizer(); W = load_base(); ev = Eval(tok, rows("val")); G = load_G(50)
    refs = {"G50 (200 random LoRAs, cosine 0.903 with the ideal)": G}
    I = load_D("/work/out/ladder/ortho r128.safetensors"); refs["ideal (14 LoRAs, windows cover everything twice)"] = I
    random.seed(42); tr = rows("train"); random.shuffle(tr); ids, kind, _ = encode(tok, tr[:6400]); data = (ids.to(dev), kind.to(dev))
    M = Dense(W); out = open(f"{OUT}/law.jsonl", "a")
    def rec(tag, D, Ls=None):
        tp = {t.split(".")[1]: round(cos(D, I, [n for n in NAMES if n.endswith(t)]), 3) for t in TYPES}
        r = dict(rule=tag, cos={k: round(cos(D, x), 4) for k, x in refs.items()}, by_type=tp, size=math.sqrt(dot(D, D) / dot(I, I)), eval=ev(merged(W, D)), loss=Ls and sum(Ls[-10:]) / 10)
        # share of each output neuron's length: is the row length flat?
        out.write(json.dumps(r) + "\n"); out.flush(); print(tag, r["cos"], tp, f"size {r['size']:.2f} acc {r['eval']['acc']:.4f} {r['eval']['by']}", flush=True)
    rec("the ideal itself", I)
    x, k = data[0][:128], data[1][:128]; acc = {n: torch.zeros_like(W[n + ".weight"]) for n in NAMES}                 # gradient at the base model, 25 batches
    for i in range(25):
        _, g = M.grad(data[0][i * 128:(i + 1) * 128], data[1][i * 128:(i + 1) * 128])
        for n in NAMES: acc[n] -= g[n] / 25
    rs = math.sqrt(dot(I, I))
    norm = lambda D: {n: D[n] * rs / math.sqrt(dot(D, D)) for n in NAMES}
    def scaled(D): c = rs / math.sqrt(dot(D, D)); return {n: D[n] * c for n in NAMES}
    rec("base gradient, raw (static)", scaled(acc))
    rec("base gradient, row-normalised (static)", scaled({n: acc[n] / acc[n].norm(dim=1, keepdim=True) / math.sqrt(DIN[n]) for n in NAMES}))
    rec("base gradient, sign (static)", scaled({n: acc[n].sign() for n in NAMES}))
    for rule, gain in (("row", 1.0), ("elem", 0.02), ("elem", 0.05), ("raw", 1.0)):
        if rule == "raw": gain = 0.02 * rs / math.sqrt(dot(acc, acc)) / 2e-4
        for seed in ((0, 1, 2, 3) if rule == "row" else (0,)):
            L = M.run(data, seed, rule, gain=gain); D = {n: M.D[n].detach().clone() for n in NAMES}; rec(f"{rule} x{gain:.3g} seed {seed}", D, L)
            if rule == "row":
                S = D if seed == 0 else {n: S[n] + D[n] for n in NAMES}
        if rule == "row": S = {n: S[n] / 4 for n in NAMES}; rec("row, mean of 4 data orders", S); save_D(S, f"{OUT}/row.safetensors"); del S
    print("LAW DONE")
