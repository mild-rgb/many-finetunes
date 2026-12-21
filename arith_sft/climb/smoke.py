"""Checks: eval of the base model and of G50 against the earlier numbers (54.85 and 83.2), and training speed."""
import time, torch, sys
from lib import *
torch.backends.cuda.matmul.allow_tf32 = False
tok = tokenizer(); W = load_base(); ev = Eval(tok, rows("val")); t = time.time()
print("base", ev(W), round(time.time() - t, 1), "s", flush=True)
G = load_G(50); print("G50", ev(merged(W, G)), flush=True)
random.seed(42); tr = rows("train"); random.shuffle(tr); ids, kind, _ = encode(tok, tr[:6400]); print("pool", ids.shape, "max trained per row", int((kind >= 0).sum(1).max()))
data = (ids.to(dev), kind.to(dev))
for r, rd, comp in ((16, None, False), (16, None, True), (128, 695, False), (128, 695, True)):
    T = Trainer(W, r, rd, compile=comp)
    for k in range(2):
        T.init(k); t = time.time(); L = T.train(data, k); torch.cuda.synchronize(); t = time.time() - t
        D = T.D(); print(r, rd, "compiled" if comp else "plain", f"{t:.1f}s loss {L[0]:.3f} {sum(L[-10:])/10:.4f} cos G50 {cos(D, G):.4f} mem {torch.cuda.max_memory_allocated()/1e9:.1f}GB", flush=True)
    print("  acc", ev(merged(W, D))["acc"], flush=True)
    del T; torch.cuda.empty_cache()
