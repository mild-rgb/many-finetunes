"""Where in the prompt do the early neurons of the 300-knob model fire? "what is a-b", 4-digit operands, all digits varied.
Prints the mean activation per token of the prompt, and how much of the variance over prompts at each digit token is explained by
the digit written there. Usage: python early.py 1.1711 5.359 ..."""
import sys
from desk import *
torch.set_grad_enabled(False); tok = tokenizer(); W0 = load_base(); G = load_G(50); W1 = merged(W0, G); g = random.Random(3); LIST = [tuple(map(int, a.split("."))) for a in sys.argv[1:]]
for op in "+-*":
    w = 3 if op == "*" else 4; q = [(g.randrange(10 ** (w - 1), 10 ** w), g.randrange(10 ** (w - 1), 10 ** w)) for _ in range(400)]
    f = {"+": lambda a, b: a + b, "-": lambda a, b: a - b, "*": lambda a, b: a * b}[op]
    P = [tok(prompt(f"what is {a}{op}{b}") + PREFILL + str(f(a, b))[:3], add_special_tokens=False)["input_ids"] for a, b in q]; n = len(P[0]); P = torch.tensor([p for p in P if len(p) == n], device=dev); lab = [tok.decode([t]) for t in P[0]]
    st = {}
    def run(W, tag):
        def hook(p, l, x):
            if p == "neur":
                for a, i in LIST:
                    if a == l: st[(a, i, tag)] = x[:, :, i].cpu()
            return x
        forward(W, P, hook=hook)
    run(W0, "base"); run(W1, "G50"); print(f"\n=== {op}   tokens: " + " ".join(f"{i}:{t!r}" for i, t in enumerate(lab)))
    dg = [i for i in range(n) if len(set(P[:, i].tolist())) > 3]
    for a, i in LIST:
        x, y = st[(a, i, "base")], st[(a, i, "G50")]; ev = []
        for j in dg:
            t = P[:, j].cpu(); m = torch.stack([x[t == u, j].mean() for u in t.unique()]); tot = x[:, j].var().item(); wth = sum((t == u).float().mean().item() * x[t == u, j].var(unbiased=False).item() for u in t.unique()); ev.append(f"{j}:{1 - wth / max(tot, 1e-9):.2f}")
        print(f"{a}.{i} base " + " ".join(f"{v:+.1f}" for v in x.mean(0).tolist())); print(f"{'':7s}G50  " + " ".join(f"{v:+.1f}" for v in y.mean(0).tolist()) + "  | variance explained by own digit " + " ".join(ev))
