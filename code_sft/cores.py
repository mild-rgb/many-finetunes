"""Mean updates ("cores"). For every task two independent sets of 7 LoRAs, rank 128, whose windows do not overlap within a set.
Two sets, because everything later is computed ACROSS sets: noise of set 0 is independent of noise of set 1, so inner products between them are unbiased.
Usage: python cores.py task[:steps] ...        writes OUTD/cores/TASK[.steps]#SET.safetensors and cores.jsonl
"""
import time
from lib_code import *
C = f"{OUTD}/cores"; os.makedirs(C, exist_ok=True); out = open(f"{OUTD}/cores.jsonl", "a"); tok = tokenizer(); W32 = load_base(); W = bf(W32); ev = Evals(tok); T = Trainer(W32); T.W = W; del W32; ORD = list(TASKS)
done = {json.loads(l)["name"] for l in open(f"{OUTD}/cores.jsonl")}
for a in sys.argv[1:]:
    task, st = (a.split(":") + ["50"])[:2]; st = int(st); S = M = None; two = []
    for q in (0, 1):
        name = f"{task}{'' if st == 50 else '.' + str(st)}#{q}"
        if name in done: two.append({n: v.cpu() for n, v in load_D(f"{C}/{name}.safetensors").items()}); continue
        S = S or Set(tok, TASKS[task]()); t = time.time(); M = {n: torch.zeros(T.shape[n], device=dev) for n in NAMES}; E = 0; one = None; Ls = []; sd = 100 * (2 * ORD.index(task) + q) + st
        for k in range(7):
            T.init(1000 * sd + k, "ortho", set_seed=sd, slot=k); L = T.train(S, 1000 * sd + k, steps=st); Ls.append(sum(L[-10:]) / 10); D = T.D(); E += dot(D, D) / 7
            if k == 0: one = ev(W, delta_of(D))
            for n in NAMES: M[n] += D[n] / 7
            del D
        r = ev(W, delta_of(M)); save_D(M, f"{C}/{name}.safetensors"); two.append({n: v.cpu() for n, v in M.items()}); s = math.sqrt(dot(M, M))
        out.write(json.dumps(dict(name=name, task=task, steps=st, set=q, core=r, single=one, train_loss=Ls, size=s, own=E / s ** 2, sec=round(time.time() - t))) + "\n"); out.flush()
        print(f"{name:14s} size {s:.2f} own {E / s ** 2:.2f} {time.time() - t:.0f}s\n    one  {short(one)}\n    core {short(r)}", flush=True)
    del M; two = [{n: v.to(dev) for n, v in x.items()} for x in two]; c = cos(*two); print(f"{a}: between sets {c:.3f}, one set vs ideal {math.sqrt(max(c, 0)):.3f}, both {math.sqrt(2 * max(c, 0) / (1 + c)):.3f}", flush=True); del two; torch.cuda.empty_cache()
print("CORES DONE")
