"""How many LoRAs does it take to recover the shared update G at cosine 0.9, if the windows are chosen instead of random?

Prediction. A LoRA shows G only through its window, the r input directions its A reads. With random windows the mean of n
LoRAs has cosine 1 / sqrt(1 + d / (n r)) with G. With windows that never overlap the mean is exactly G on the covered
directions and zero elsewhere, so the cosine is sqrt(n r / d), and at n = d / r it is 1 up to data-order noise.
For d = 896, r = 16 and cosine 0.9 that is 238 random windows against 45 non-overlapping ones.

Reference: G50, the mean of 200 random-window LoRAs from the earlier work, whose own cosine with the ideal is 0.903 (measured
there from two halves). Cosine with the ideal = cosine with G50 / 0.903; two independent sets also give it without G50.
"""
import sys
from lib import *
torch.backends.cuda.matmul.allow_tf32 = False
OUT = "/work/out/ladder"; os.makedirs(OUT, exist_ok=True); out = open(f"{OUT}/ladder.jsonl", "a")
def rec(**k): out.write(json.dumps(k) + "\n"); out.flush(); print(k, flush=True)
tok = tokenizer(); W = load_base(); ev = Eval(tok, rows("val")); G = load_G(50); REF = 0.903
random.seed(42); tr = rows("train"); random.shuffle(tr); ids, kind, _ = encode(tok, tr[:6400]); data = (ids.to(dev), kind.to(dev))
ND = [n for n in NAMES if not n.endswith("down_proj")]; DN = [n for n in NAMES if n.endswith("down_proj")]
def run(tag, r, rd, n, windows, sets=(0,), freeze=False, marks=()):
    T = Trainer(W, r, rd, freeze_A=freeze); means = []
    for q in sets:
        S = {m: torch.zeros_like(G[m]) for m in NAMES}; E = 0.0; accs = []; t = time.time()
        for k in range(n):
            T.init(1000 * q + k, windows, set_seed=q, slot=k); L = T.train(data, 1000 * q + k); D = T.D(); E += dot(D, D) / n
            if k < 3: accs.append(ev(merged(W, D))["acc"])
            for m in NAMES: S[m] += D[m]
            if k + 1 in marks or k + 1 == n:
                rec(tag=tag, set=q, n=k + 1, cos_ref=cos(S, G), cos=cos(S, G) / REF, cos_nodown=cos(S, G, ND) / REF, cos_down=cos(S, G, DN) / REF, loss=sum(L[-10:]) / 10)
        for m in NAMES: S[m] /= n
        a = ev(merged(W, S)); rec(tag=tag, set=q, n=n, r=r, r_down=rd, windows=windows, single_acc=accs, mean=a, sec=time.time() - t,
            size=math.sqrt(dot(S, S) / dot(G, G)), energy=E, own=E / dot(S, S)); means.append({m: S[m].cpu() for m in NAMES})
    if len(means) == 2:
        A, B = ({m: x[m].to(dev) for m in NAMES} for x in means); c = cos(A, B)
        rec(tag=tag, two_sets=c, one_set_vs_ideal=math.sqrt(max(c, 0)), both_vs_ideal=math.sqrt(2 * c / (1 + c)), nodown=cos(A, B, ND), down=cos(A, B, DN))
        save_D({m: (A[m] + B[m]) / 2 for m in NAMES}, f"{OUT}/{tag}.safetensors")
    del T; torch.cuda.empty_cache()
JOBS = {
 "full":  lambda: run("full window (A = whole rotation, frozen)", 896, 4864, 1, "ortho", (0, 1), freeze=True),
 "r128":  lambda: run("ortho r128", 128, 695, 7, "ortho", (0, 1), marks=range(1, 8)),
 "r16o":  lambda: run("ortho r16", 16, 87, 56, "ortho", (0,), marks=(1, 2, 4, 8, 16, 28, 45, 56)),
 "r16r":  lambda: run("random r16", 16, 87, 56, "random", (0,), marks=(1, 2, 4, 8, 16, 28, 45, 56)),
}
for j in sys.argv[1:]: JOBS[j]()
print("LADDER DONE")
