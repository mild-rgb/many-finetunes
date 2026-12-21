"""Speed, memory and learning check: single LoRAs on code at a few step counts and learning rates."""
import time
from lib_code import *
tok = tokenizer(); W32 = load_base(); W = bf(W32); ev = Evals(tok); print("base", short(ev(W)), flush=True); S = Set(tok, rows("code_train")); print("tokens", S.len.float().mean().item(), int(S.len.max()), "answer", (S.len - S.p).float().mean().item())
T = Trainer(W32)
for steps, lr in ((50, 2e-4), (50, 4e-4), (200, 2e-4)):
    T.init(0, "ortho", set_seed=90, slot=0); t = time.time(); L = T.train(S, 0, steps=steps, lr=lr); t = time.time() - t; r = ev(W, delta_of(T.D()))
    print(f"steps {steps} lr {lr} {t:.0f}s loss {L[0]:.3f} {sum(L[-10:]) / 10:.3f} mem {torch.cuda.max_memory_allocated() / 1e9:.1f}GB |", short(r), flush=True)
print("PILOT DONE")
