"""Fault finding in + and -: put one stage of the digit circuit right at a time and count the digits that become right.
At the position that writes a digit:   layer 16 fetches four digits (this place and the next one, of the larger and the smaller number)
  -> MLP 16-18 decide the carry or borrow from the NEXT place -> MLP 19-22 turn the clock -> the digit is read out.
Stages put right:
  fetch   the output of attention layer 16 is replaced by its clean value for the true four digits (a linear fit on other questions)
  carry   as fetch, but the "next place" shown to the circuit is the first place to the right that is not undecided
          (undecided: 9 in sum for +, equal digits for -); so the carry the circuit computes from one place is the true one
  hour    after layer 21, the component in the ten hour means is replaced by the mean of the true hour"""
from census import *
torch.set_grad_enabled(True); torch.set_grad_enabled(False)
def items(rs, s):
    """per answer digit: question row, answer position offset, place, four digits (10 = none), the same with the decisive next place, digit"""
    out = []
    for q, r in enumerate(rs):
        a, b = (r["b"], r["a"]) if s == "neg" else (r["a"], r["b"]); S = str(abs(r["ans"])); m = len(S); d = lambda x, k: int(str(x)[-1 - k]) if 0 <= k < len(str(x)) else 10; z = lambda v: 0 if v == 10 else v
        for j, c in enumerate(S):
            k = m - 1 - j; u = k - 1
            while u >= 0 and (z(d(a, u)) + z(d(b, u)) == 9 if s == "add" else z(d(a, u)) == z(d(b, u))): u -= 1
            out.append((q, j + (s == "neg"), k, d(a, k), d(b, k), d(a, k - 1), d(b, k - 1), d(a, u), d(b, u), int(c), int(u != k - 1)))
    return torch.tensor(out, device=dev)
class Task:
    def __init__(self, rs, s): i, k, n = encode(tok, rs); self.ids, self.n, self.t = i.to(dev), n.to(dev), items(rs, s); self.p = self.n[self.t[:, 0]] - 1 + self.t[:, 1]
def go(W, T, point=None, layer=None, new=None, grab=()):
    """run; at (point, layer) the vector at every digit position is replaced by new[item]; returns logits of the digits per item and grabbed activations"""
    L = torch.zeros(len(T.t), 10, device=dev); G = {g: torch.zeros(len(T.t), 896, device=dev) for g in grab}
    for a in range(0, len(T.ids), 200):
        it = ((T.t[:, 0] >= a) & (T.t[:, 0] < a + 200)).nonzero()[:, 0]; r, p = T.t[it, 0] - a, T.p[it]
        def hook(t, l, x):
            if (t, l) == (point, layer): x = x.clone(); x[r, p] = new(it, x[r, p])
            if (t, l) in G: G[t, l][it] = x[r, p]
            return x
        L[it] = forward(W, T.ids[a:a + 200], hook=hook)[r, p] @ W["embed_tokens.weight"][DG].T
    return L, G
def design(t, c): return torch.cat([F.one_hot(t[:, c[i]], 11) for i in range(4)] + [F.one_hot(t[:, 2].clamp(max=5), 6), F.one_hot((t[:, 1] - (t[:, 1].min() if len(t) else 0)).clamp(max=6), 7)], 1).float()
if __name__ == "__main__":
    for tag, W in (("base with the minus neuron flipped", apply(W0, {"n22.762": -3.0})), ("G50", merged(W0, load_G(50)))):
        print(f"\n######## {tag}   (digit accuracy; whole answers in brackets)")
        for s in ("add", "sub", "neg"):
            tr, te = Task(by[s][500:], s), Task(by[s][:500], s); _, G = go(W, tr, grab=(("attn", 16), ("resid", 21))); y = tr.t[:, 9]
            X = design(tr.t, (3, 4, 5, 6)); B = torch.linalg.solve(X.T @ X + torch.eye(X.shape[1], device=dev), X.T @ G["attn", 16]); r2 = 1 - (G["attn", 16] - X @ B).pow(2).sum() / (G["attn", 16] - G["attn", 16].mean(0)).pow(2).sum()
            M = torch.stack([G["resid", 21][y == v].mean(0) for v in range(10)]); mu = M.mean(0); S = torch.linalg.qr((M - mu).T)[0][:, :9]; t = te.t; c = t[:, 9]
            runs = {"as is": go(W, te)[0], "fetch": go(W, te, "attn", 16, lambda i, x: design(t[i], (3, 4, 5, 6)) @ B)[0], "fetch + carry": go(W, te, "attn", 16, lambda i, x: design(t[i], (3, 4, 7, 8)) @ B)[0],
                    "carry only": go(W, te, "attn", 16, lambda i, x: x + (design(t[i], (3, 4, 7, 8)) - design(t[i], (3, 4, 5, 6))) @ B)[0], "hour": go(W, te, "resid", 21, lambda i, x: x + ((M[c[i]] - x) @ S) @ S.T)[0]}
            ok0 = runs["as is"].argmax(1) == c; tie = t[:, 10] == 1; print(f"\n{s}: {len(t)} digits, {tie.float().mean():.2f} have an undecided next place; the linear fetch model explains {r2:.2f} of the layer 16 output")
            for k, L in runs.items():
                ok = L.argmax(1) == c; wh = torch.ones(500, dtype=torch.bool, device=dev); wh[t[~ok, 0]] = False
                print(f"  {k:14s} {ok.float().mean():.3f} [{wh.float().mean():.3f}]   next place decided {ok[~tie].float().mean():.3f}   undecided {ok[tie].float().mean():.3f}   of the wrong digits, now right {ok[~ok0].float().mean():.2f}; of the right ones, now wrong {(~ok[ok0]).float().mean():.3f}")
    print("FAULT DONE")
