"""Does more variety in the training programs carry over to unseen programs? Single LoRAs, 200 steps, on: the 69 families, random programs, half and half,
and on fewer families. Read the column code_new (16 held-out families)."""
import time
from lib_code import *
tok = tokenizer(); W32 = load_base(); W = bf(W32); ev = Evals(tok, ("arith_val", "snip_val", "words_val", "code_val", "code_new", "code_long", "rand_val")); T = Trainer(W32); T.W = W; del W32; c, r = rows("code_train"), rows("rand_train"); g = random.Random(4); fs = sorted({x["fam"] for x in c}); g.shuffle(fs)
out = open(f"{OUTD}/variety.jsonl", "a"); keys = ("arith_val", "snip_val", "words_val", "code_val", "code_new", "code_long", "rand_val"); b = ev(W); out.write(json.dumps(dict(tag="base", r=b)) + "\n"); print("base", short(b, keys), flush=True)
mixd = [x for p in zip(c, r) for x in p]
for tag, rs, st in (("random programs", r, 200), ("69 families + random", mixd, 200), ("69 families", c, 200), ("8 families", [x for x in c if x["fam"] in fs[:8]], 200), ("24 families", [x for x in c if x["fam"] in fs[:24]], 200)):
    S = Set(tok, rs[:26000]); T.init(1, "ortho", set_seed=91, slot=0); t = time.time(); T.train(S, 1, steps=st); D = T.D(); v = ev(W, delta_of(D)); out.write(json.dumps(dict(tag=tag, steps=st, r=v)) + "\n"); out.flush(); print(f"{tag:24s} {time.time() - t:.0f}s", short(v, keys), flush=True); del S, D
print("PILOT2 DONE")
