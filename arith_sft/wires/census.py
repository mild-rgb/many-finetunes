"""Which digits of which answers are wrong, and by how much? Teacher-forced: every answer digit is asked with the right digits before it,
so an error belongs to the digit where it is made. Unseen training questions, 1,500 per skill. Models: base, base with the minus
neuron flipped, G50.   place = 0 for the last digit; lead = 0 for the first digit written."""
import sys, collections
sys.path.insert(0, "/work/climb")
from desk import *
import numpy as np
torch.set_grad_enabled(False); tok = tokenizer(); W0 = load_base(); by = train_by_skill(1500, 40000)
DG = torch.tensor([tok(str(d), add_special_tokens=False)["input_ids"][0] for d in range(10)], device=dev)
def digits(W, rs):
    """per question: list of (place, true digit, predicted digit among 0-9, true wins over the whole vocabulary)"""
    ids, kind, n = encode(tok, rs); out = [[] for _ in rs]
    for a in range(0, len(rs), 250):
        i, k = ids[a:a + 250].to(dev), kind[a:a + 250].to(dev); L = forward(W, i) @ W["embed_tokens.weight"].T
        for q in range(len(i)):
            p = (k[q] == DIG).nonzero()[:, 0]; l = L[q, p - 1]; t = i[q, p]; d = l[:, DG].argmax(-1).tolist(); w = (l.argmax(-1) == t).tolist(); m = len(p)
            out[a + q] = [(m - 1 - j, int(tok.decode([t[j]])), d[j], w[j]) for j in range(m)]
    return out
if __name__ == "__main__":
    for tag, W in (("base", W0), ("minus fixed", apply(W0, {"n22.762": -3.0})), ("G50", merged(W0, load_G(50)))):
        print(f"\n######## {tag}")
        for s in SKILLS:
            rs = by[s]; O = digits(W, rs); full = np.mean([all(w for *_, w in o) for o in O])
            print(f"\n{s}: all digits right {full:.3f}")
            T = collections.defaultdict(list)
            for r, o in zip(rs, O):
                for pl, t, d, w in o: T[len(o), pl].append((t, d, w))
            for m in sorted({k[0] for k in T}): print(f"   {m}-digit answers (n={len(T[m, 0]):4d}) accuracy per digit, first to last: " + " ".join(f"{np.mean([x[1] == x[0] for x in T[m, p]]):.2f}" for p in range(m - 1, -1, -1)))
            E = collections.Counter((d - t + 5) % 10 - 5 for v in T.values() for t, d, _ in v if d != t); n = sum(E.values()); print("   wrong digits off by: " + "  ".join(f"{k:+d}:{100 * E[k] / n:.0f}%" for k in sorted(E, key=lambda k: -E[k])), f"(n={n})")
            if s in ("add", "sub", "neg"):                                       # carries: how far away does the carry or borrow into this place get decided?
                C = collections.defaultdict(list)
                for r, o in zip(rs, O):
                    a, b = r["a"], r["b"]
                    if s == "neg": a, b = b, a
                    A, B = [[(x // 10 ** i) % 10 for i in range(8)] for x in (a, b)]
                    for pl, t, d, w in o:
                        ties = 0
                        while ties < pl and (A[pl - 1 - ties] + B[pl - 1 - ties] == 9 if s == "add" else A[pl - 1 - ties] == B[pl - 1 - ties]): ties += 1
                        lo = 10 ** pl; ci = int((a % lo) + (b % lo) >= lo) if s == "add" else int((a % lo) < (b % lo)); C[min(ties, 3), ci, pl == 0].append(((d - t + 5) % 10 - 5))
                for k in sorted(C):
                    if not k[2]: v = np.array(C[k]); print(f"   carry/borrow in = {k[1]}, undecided places to the right {k[0]}: wrong {np.mean(v != 0):.3f} (off by +1 {np.mean(v == 1):.3f}, -1 {np.mean(v == -1):.3f})  n={len(v)}")
    print("CENSUS DONE")
