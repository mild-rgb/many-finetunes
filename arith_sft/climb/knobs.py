"""The gradient of the arithmetic loss in coordinates a person can read.

Every knob is a gain that is 1 in the base model, and every knob is also a plain weight edit:
  head output gain    (layer, head): scales that head's 64 columns of o_proj          336 knobs
  head sharpness      (layer, head): scales that head's 64 rows of q_proj             336 knobs
  neuron gain         (layer, neuron): scales one column of down_proj             116,736 knobs
plus one additive direction per layer (the gradient with respect to a constant vector added to the MLP output).
Stage "grad": minus the gradient of the per-question answer loss, per skill, at base + t G50 for t = 0, 0.25, 0.5, 1.
All of it uses training questions, never the validation set.
"""
import sys
from lib import *
OUT = "/work/out/knobs"; os.makedirs(OUT, exist_ok=True)
def train_by_skill(n, lo=20000):
    """n questions per skill from the part of the training file that no LoRA of 50 steps has seen."""
    random.seed(42); tr = rows("train"); random.shuffle(tr); by = {k: [] for k in SKILLS}
    for r in tr[lo:]:
        if len(by[skill(r)]) < n: by[skill(r)].append(r)
    return by
class Knobs:
    def __init__(self):
        self.z = torch.ones(24, NH, device=dev); self.q = torch.ones(24, NH, device=dev); self.u = torch.ones(24, 4864, device=dev); self.b = torch.zeros(24, 896, device=dev)
    def req(self):
        for p in self.all(): p.requires_grad_(True); p.grad = None
        return self
    def all(self): return [self.z, self.q, self.u, self.b]
    def hook(self, point, l, x):
        if point == "z": return x * self.z[l].to(x.dtype)[None, None, :, None]
        if point == "q": return x * self.q[l].to(x.dtype)[None, :, None, None]
        if point == "neur": return x * self.u[l].to(x.dtype)
        if point == "mlp": return x + self.b[l].to(x.dtype)
        return x
def answer_loss(W, ids, kind, hook, reduce=True):
    m = (kind[:, 1:] >= 1) & (kind[:, 1:] <= 3); h = forward(W, ids, hook=hook)[:, :-1][m]
    nll = F.cross_entropy((h @ W["embed_tokens.weight"].T).float(), ids[:, 1:][m], reduction="none")
    return nll.sum() / len(ids)
if __name__ == "__main__":
    torch.set_float32_matmul_precision("high")
    tok = tokenizer(); W0 = load_base(); G = load_G(50); by = train_by_skill(400); res = {}
    for t in (0, 0.25, 0.5, 1.0):
        W = merged(W0, G, t) if t else W0
        for s in SKILLS:
            ids, kind, _ = encode(tok, by[s]); ids, kind = ids.to(dev), kind.to(dev); K = Knobs().req(); L = 0; sq = [torch.zeros_like(p) for p in K.all()]
            for i in range(0, 400, 40):
                l = answer_loss(W, ids[i:i + 40], kind[i:i + 40], K.hook); L += l.item() / 10
                g = torch.autograd.grad(l, K.all())
                for a, b, p in zip(g, sq, K.all()): p.grad = -a / 10 if p.grad is None else p.grad - a / 10; b += a * a / 10
            for nm, p, q in zip("zqub", K.all(), sq):
                res[f"{t}/{s}/{nm}"] = p.grad.cpu(); res[f"{t}/{s}/{nm}_se"] = ((q - p.grad ** 2).clamp(min=0) / 9).sqrt().cpu()
            z, q, u = K.z.grad, K.q.grad, K.u.grad
            top = lambda g, k, w: "  ".join(f"{i // w}.{i % w}:{g.flatten()[i].item():+.2f}" for i in g.abs().flatten().topk(k).indices.tolist())
            print(f"\nt={t} {s}: loss {L:.3f}\n  head gain   {top(z, 10, NH)}\n  sharpness   {top(q, 10, NH)}\n  neurons     {top(u, 14, 4864)}\n  mlp gain    " + " ".join(f"{l}:{v:+.2f}" for l, v in enumerate(u.sum(1).tolist())), flush=True)
    torch.save(res, f"{OUT}/grads.pt"); print("KNOBS DONE")
