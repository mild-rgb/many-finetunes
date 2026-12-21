"""The mixing desk: hand edits of the base model, each one a gain on a named head or neuron, applied as a real weight edit.

  n L.I=g   neuron I of layer L: its column of down_proj times g
  h L.H=g   head H of layer L: its 64 columns of o_proj times g
  s L.H=g   sharpness of head L.H: its 64 rows of q_proj (and bias) times g

Usage
  python desk.py try "n22.762=0" "n22.762=0 n23.3111=0" ...      score edit lists on 2,000 unseen training questions
  python desk.py climb ROUNDS NAME ["start edits"]               follow the gradient one knob at a time: take the knobs with the
        largest gradient, line-search each on training questions, keep the single best move, repeat. Saves every round.
  python desk.py val "edits" ...                                 score on the validation set (kept for the end)
"""
import sys
from knobs import *
OUT = "/work/out/desk"; os.makedirs(OUT, exist_ok=True)
torch.set_float32_matmul_precision("high")
def parse_edits(s): return {m[0] + m[1]: float(m[2]) for m in re.findall(r"([nhs])(\d+\.\d+)=(-?[\d.]+)", s)}
def show(e): return " ".join(f"{k}={v:g}" for k, v in e.items())
def apply(W0, e):
    W = dict(W0)
    for k, g in e.items():
        l, i = map(int, k[1:].split("."))
        if k[0] == "n": nm, sl = [f"layers.{l}.mlp.down_proj.weight"], (slice(None), i)
        elif k[0] == "h": nm, sl = [f"layers.{l}.self_attn.o_proj.weight"], (slice(None), slice(i * 64, i * 64 + 64))
        else: nm, sl = [f"layers.{l}.self_attn.q_proj.weight", f"layers.{l}.self_attn.q_proj.bias"], (slice(i * 64, i * 64 + 64),)
        for n in nm:
            if W[n] is W0[n]: W[n] = W0[n].clone()
            W[n][sl] *= g
    return W
@torch.no_grad()
def loss_by(W, sets):
    return {s: sum(answer_loss(W, i[a:a + 250], k[a:a + 250], None).item() * len(i[a:a + 250]) for a in range(0, len(i), 250)) / len(i) for s, (i, k) in sets.items()}
def objective(L): return sum(L.values()) / 5
def grads(W, sets):
    K = Knobs().req(); tot = [torch.zeros_like(p) for p in K.all()]
    for s, (i, k) in sets.items():
        for a in range(0, len(i), 40):
            g = torch.autograd.grad(answer_loss(W, i[a:a + 40], k[a:a + 40], K.hook) * len(i[a:a + 40]) / len(i) / 5, K.all())
            for t, x in zip(tot, g): t -= x
    return dict(zip("hsn", (tot[0], tot[1], tot[2])))
if __name__ == "__main__":
    tok = tokenizer(); W0 = load_base(); mode = sys.argv[1]
    enc = lambda rs: tuple(x.to(dev) for x in encode(tok, rs)[:2])
    if mode in ("try", "val"):
        if mode == "val": ev = Eval(tok, rows("val"))
        else: b = train_by_skill(400, 40000); ev = Eval(tok, [r for s in SKILLS for r in b[s]])
        for a in sys.argv[2:]:
            r = ev(apply(W0, parse_edits(a))); print(f"{r['acc']:.4f} loss {r['loss']:.4f} fmt {r['fmt']:.2f} | " + " ".join(f"{s} {r['by'][s][0]:.3f}/{r['nll'][s]:.2f}" for s in SKILLS) + f" | {a[:300]}", flush=True)
    if mode == "climb":
        R, name = int(sys.argv[2]), sys.argv[3]; e = parse_edits(sys.argv[4]) if len(sys.argv) > 4 else {}
        n = int(os.environ.get("NQ", 120)); only = os.environ.get("KINDS", "hsn"); b = train_by_skill(3 * n, 20000)
        val = Eval(tok, [r for s, x in train_by_skill(200, 40000).items() for r in x]); out = open(f"{OUT}/{name}.jsonl", "a")
        for t in range(R):
            sets = {s: enc(random.Random(t).sample(b[s], n)) for s in SKILLS}; W = apply(W0, e); base = loss_by(W, sets); g = grads(W, sets)
            cand = []
            for k in only:                                                   # first-order gain of moving a knob by its natural step
                x = g[k]; idx = x.abs().flatten().topk(8).indices.tolist(); w = x.shape[1]
                cand += [(abs(x.flatten()[i].item()), f"{k}{i // w}.{i % w}", x.flatten()[i].item()) for i in idx]
            cand = sorted(cand, reverse=True)[:12]; best = (objective(base), None, None)
            for _, k, sl in cand:
                cur = e.get(k, 1.0); last = 1e9
                for d in (0.5, 1.0, 2.0, 4.0):                               # walk up the slope while it still helps
                    v = round(cur + math.copysign(d, sl) * (1 if k[0] == "n" else 0.5), 3); o = objective(loss_by(apply(W0, {**e, k: v}), sets))
                    if o < best[0]: best = (o, k, v)
                    if o > last: break
                    last = o
            if best[1] is None: print("no move helps"); break
            e[best[1]] = best[2]; r = val(apply(W0, e))
            out.write(json.dumps(dict(round=t, edits=e, before=objective(base), after=best[0], acc=r["acc"], by=r["by"], nll=r["nll"], fmt=r["fmt"])) + "\n"); out.flush()
            print(f"{t:2d} {best[1]}={best[2]:g} train loss {objective(base):.3f} -> {best[0]:.3f} | acc {r['acc']:.3f} " + " ".join(f"{s} {r['by'][s][0]:.2f}" for s in SKILLS), flush=True)
        print("CLIMB DONE", show(e))
