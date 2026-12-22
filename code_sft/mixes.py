"""Training data for the predictors: 44 updates trained on random mixtures of ten skills, at random length and learning rate.
Each is one LoRA with a full, frozen window (A = a whole rotation), the cheapest single run that sees every input direction.
Stored: the recipe, loss per skill, the update itself, how much it scales each neuron, and what each neuron says at the first answer position.
"""
import time
from lib_code import *
C = f"{OUTD}/mixes"; os.makedirs(C, exist_ok=True); tok = tokenizer(); W32 = load_base(); W = bf(W32); ev = Evals(tok, n=1000)
ct = rows("code_train"); sk = lambda r: skill(dict(op=r["op"], ans=int(r["ans"]))); ar = rows("arith_train")
POOL = {s: [r for r in ar if sk(r) == s] for s in SKILLS} | {"snip": rows("snip_train"), "words": rows("words_train"), "code_ar": [r for r in ct if REAL(r)], "code_count": [r for r in ct if not REAL(r) and not NONE(r)], "code_noar": [r for r in ct if NONE(r)]}
PN = list(POOL); off, allr = {}, []
for k in PN: off[k] = (len(allr), min(len(POOL[k]), 6000)); allr += POOL[k][:6000]
S = Set(tok, allr); T = Trainer(W32, 896, 4864, freeze_A=True); T.W = W; del W32; g = random.Random(17)
probe = {k: Set(tok, POOL[k][-60:]) for k in PN}
@torch.no_grad()
def units(delta, keep=None):
    first, xy, xx = [], torch.zeros(24, 4864, device=dev), torch.zeros(24, 4864, device=dev); out = {}
    for k, P in probe.items():
        ix = torch.arange(P.n, device=dev); x, *_ = P.batch(ix); m = x != PAD; fr = torch.zeros(24, 4864, device=dev)
        def hook(p, l, v):
            if p == "neur":
                fr[l] = v[ix, P.p[ix] - 1].float().mean(0); a = v[m].float()
                if keep is None: out[k, l] = a.half().cpu()
                else: u = keep[k, l].to(dev).float(); xy[l] += (u * a).sum(0); xx[l] += (u * u).sum(0)
            return v
        forward(W, x, delta, hook); first.append(fr.half().cpu())
    return (torch.stack(first), out) if keep is None else (torch.stack(first), (xy / xx.clamp(min=1e-6)).half().cpu())
f0, keep = units(None); base = ev(W); torch.save(f0, f"{C}/base_first.pt"); out = open(f"{OUTD}/mixes.jsonl", "a"); out.write(json.dumps(dict(i=-1, r=base)) + "\n"); have = {json.loads(l)["i"] for l in open(f"{OUTD}/mixes.jsonl") if l.strip()}
for i in range(int(sys.argv[1]) if len(sys.argv) > 1 else 44):
    w = [g.gammavariate(.35, 1) for _ in PN]; w = [x / sum(w) for x in w]; steps = g.choice([15, 25, 40]); lr = 2e-4 * 2 ** g.uniform(-1, 1); q = torch.Generator().manual_seed(500 + i)
    if i in have: continue
    c = torch.multinomial(torch.tensor(w), steps * 128, True, generator=q); st = torch.tensor([off[k][0] for k in PN]); ln = torch.tensor([off[k][1] for k in PN]); pick = (st[c] + (torch.rand(len(c), generator=q) * ln[c]).long()).to(dev)
    t = time.time(); T.init(0, "ortho", set_seed=7000 + i); L = T.train(S, 0, steps=steps, lr=lr, pick=pick, tokens=2500); D = T.D(); d = delta_of(D); r = ev(W, d); f, gn = units(d, keep)
    save_D(D, f"{C}/{i}.safetensors"); torch.save((f, gn), f"{C}/{i}.pt"); out.write(json.dumps(dict(i=i, w=dict(zip(PN, w)), steps=steps, lr=lr, r=r, size=math.sqrt(dot(D, D)))) + "\n"); out.flush()
    print(i, f"{time.time() - t:.0f}s steps {steps} lr {lr:.1e}", " ".join(f"{k}:{x:.2f}" for k, x in zip(PN, w) if x > .05), "|", short(r), flush=True); T.rot = {}; del D, d
print("MIXES DONE")
