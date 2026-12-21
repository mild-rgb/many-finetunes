"""The hyperparameter sweep. Every setting ("cell") is trained as a set of 7 LoRAs whose rank-128 windows do not overlap, so
the mean of the 7 is the setting's core update (cosine with the ideal checked by a second, independent set for some cells).
For each cell: single-LoRA accuracy, accuracy and per-skill loss of the core, size, own-to-shared energy, cosines.
Cores are written to /work/out/cells/CELL.safetensors. Usage: python cells.py [cell ...]   (default: all that are missing)
"""
import sys
from lib import *
torch.backends.cuda.matmul.allow_tf32 = False
OUT = "/work/out/cells"; os.makedirs(OUT, exist_ok=True); out = open(f"{OUT}/cells.jsonl", "a")
tok = tokenizer(); W = load_base(); ev = Eval(tok, rows("val")); G = load_G(50)
random.seed(42); tr = rows("train"); random.shuffle(tr)
nd = lambda x: len(str(abs(x)))
FILT = {
 "all": lambda r: True, "add": lambda r: r["op"] == "+", "sub": lambda r: r["op"] == "-", "mul": lambda r: r["op"] == "*", "div": lambda r: r["op"] == "/",
 "neg": lambda r: skill(r) == "neg", "pos": lambda r: skill(r) == "sub", "nosub": lambda r: r["op"] != "-", "noneg": lambda r: r["ans"] >= 0,
 "muldiv": lambda r: r["op"] in "*/", "short": lambda r: max(nd(r["a"]), nd(r["b"])) <= 2, "long": lambda r: min(nd(r["a"]), nd(r["b"])) >= 3,
}
pools = {}
def pool(name, n=6400, seed=0):
    if (name, n) not in pools:
        if name == "wrong":                                          # right format, answers shuffled between questions of one skill
            rs = tr[:n]; g = random.Random(5); a = [r["ans"] for r in rs]
            for s in SKILLS:
                ix = [i for i, r in enumerate(rs) if skill(r) == s]; p = ix[:]; g.shuffle(p)
                for i, j in zip(ix, p): a[i] = rs[j]["ans"]
            i, k, _ = encode(tok, rs, a)
        else:
            rs = [r for r in tr if FILT[name](r)][:n]; i, k, _ = encode(tok, rs)
        if i.shape[1] < 37: i, k = F.pad(i, (0, 37 - i.shape[1]), value=PAD), F.pad(k, (0, 37 - k.shape[1]), value=-1)
        pools[(name, n)] = (i.to(dev), k.to(dev))
    return pools[(name, n)]
lay = lambda n: int(n.split(".")[1]); ATT = lambda n: "self_attn" in n; MLP = lambda n: "mlp" in n
ALL, ANS = (0, 1, 2, 3, 4), (1, 2, 3, 4)
CELLS = {"ref": {}}
for x, t in ((2.5e-5, "2.5e-5"), (5e-5, "5e-5"), (1e-4, "1e-4"), (4e-4, "4e-4"), (8e-4, "8e-4"), (1.6e-3, "1.6e-3")): CELLS[f"lr{t}"] = dict(lr=x)
for s in (6, 12, 25, 100, 200): CELLS[f"steps{s}"] = dict(steps=s, n=max(6400, s * 128))
for b in (16, 32): CELLS[f"bs{b}"] = dict(bs=b)
CELLS |= {"ans": dict(mask=ANS), "digits": dict(mask=(2,)), "signonly": dict(mask=(1,)), "format": dict(mask=(0,)), "wrong": dict(data="wrong")}
for d in FILT:
    if d != "all": CELLS[f"data_{d}"] = dict(data=d)
CELLS |= {"attn": dict(targets=ATT), "mlp": dict(targets=MLP), "L0-7": dict(targets=lambda n: lay(n) < 8), "L8-15": dict(targets=lambda n: 8 <= lay(n) < 16),
          "L16-23": dict(targets=lambda n: lay(n) >= 16), "sgd": dict(opt="sgd", lr=float(os.environ.get("SGD_LR", 0.3))), "frozenA": dict(lrA=0.0), "noclip": dict(clip=0)}
g = random.Random(11)                                                # random combinations, for the predictor
for i in range(12):
    s = g.choice([12, 25, 50, 100]); CELLS[f"mix{i:02d}"] = dict(lr=round(2e-4 * 2 ** g.uniform(-2, 2), 6), steps=s, bs=g.choice([32, 64, 128]), mask=g.choice([ALL, ANS]),
        data=g.choice(["all", "all", "add", "sub", "muldiv", "noneg", "nosub", "short", "long"]))
def desc(c): return {k: (v if not callable(v) else "layers") for k, v in c.items()}
if __name__ == "__main__":
    done = {json.loads(l)["cell"] for l in open(f"{OUT}/cells.jsonl")}; T = Trainer(W, 128, 695)
    for name in (sys.argv[1:] or CELLS):
        c = dict(CELLS[name.split("#")[0]]); q = int(name.split("#")[1]) if "#" in name else 0          # ref#1 = a second set
        if name in done: continue
        info = desc(c); data = pool(c.pop("data", "all"), c.pop("n", 6400)); t = time.time()
        S = {m: torch.zeros_like(G[m]) for m in NAMES}; E = 0.0; single = []; Ls = []
        for k in range(7):
            T.init(1000 * q + k, "ortho", set_seed=q, slot=k); L = T.train(data, 1000 * q + k, **c); D = T.D(); E += dot(D, D) / 7; Ls.append(sum(L[-10:]) / len(L[-10:]))
            if k < 2: single.append(ev(merged(W, D)))
            for m in NAMES: S[m] += D[m] / 7
            del D
        r = dict(cell=name, info=info, single=[x["acc"] for x in single], single_loss=[x["loss"] for x in single], core=ev(merged(W, S)), train_loss=Ls,
                 size=math.sqrt(dot(S, S) / dot(G, G)), own=E / dot(S, S), cos_G50=cos(S, G) / 0.903, sec=round(time.time() - t, 1))
        save_D(S, f"{OUT}/{name}.safetensors"); out.write(json.dumps(r) + "\n"); out.flush()
        print(f"{name:12s} single {r['single'][0]:.3f} core {r['core']['acc']:.4f} loss {r['core']['loss']:.4f} fmt {r['core']['fmt']:.3f} size {r['size']:.2f} cos {r['cos_G50']:.3f} own {r['own']:.1f} {r['sec']}s", {k: v[0] for k, v in r["core"]["by"].items()}, flush=True)
    print("CELLS DONE")
