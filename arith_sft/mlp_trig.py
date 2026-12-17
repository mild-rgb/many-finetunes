"""Inside the MLPs: do they compute the answer digit with trig identities (products of cos / sin of the two operand digits), as in
Nanda et al.'s modular-addition network? And is the comparator's step computed from its mod-10 circle? Follow-up to sub_circuit.py and
sign_circuit.py (stage cmp).

Notation. Two digits x, y in 0..9 and a bit e. Any table over (x, y) is split by its 2D Fourier frequencies (k1, k2) on Z10 x Z10:
    const (0,0) | x-only (k,0): a function of x alone | y-only (0,k) | diff (k,-k), k != 5: functions of (x - y) mod 10 |
    sum (k,k), k != 5: functions of (x + y) mod 10 | parity (5,5): (-1)^(x+y), both a function of x-y and of x+y | other: every other (k1, k2)
Frequency group k = min(k, 10 - k) in 1..5 (k and 10-k are the same real wave). A trig-identity circuit takes cos / sin (k x) and cos / sin (k y)
as separate inputs (x-only and y-only at frequency k), multiplies them inside neurons (SwiGLU: silu(gate) * up is a product), and so writes
cos / sin (k (x - y)) (diff, same k) for subtraction or k (x + y) (sum) for addition.

Stages (python mlp_trig.py OUT stage ...):
  dig   the answer position P that writes answer digit 3 (the tens digit) of 4-digit operands with a 4-digit result. x = digit 3 of the larger
        number (subtraction) or of a (addition), y = the same digit of the smaller number / of b, e = the borrow / carry into that place.
        Conditions sub_pos (a > b), sub_neg (a < b), add. For MLPs 15-23 at P: cell means of the MLP input, gate and up pre-activations, neuron
        activations, MLP output, and the residual; their Fourier energy grids (full and split-half), a per-neuron analysis, and causal tests:
        remove frequency classes from an MLP's output or from its input (per cell, so the per-prompt noise is kept) and measure the digit.
  cmp   the compare stage at b_k (k = 2 and 3, earlier digits tied): x = a_k, y = b_k. The same tables for MLPs 8-12, and the test of whether the
        step sign(b_k - a_k) is computed from the circle (functions of (b_k - a_k) mod 10): remove the circle from the input of MLPs 9-11 and
        measure the step those MLPs write, the step in the residual after layer 11, and the LD gap at the last position.
Outputs: OUT/trig_<stage>.json. Env as sign_circuit.py (SMOKE, SC_G, SC_TF32, SC_UPLOAD), TRIG_M=base,G50.
"""
import sys, os
_av = sys.argv[:]; sys.argv = [_av[0], _av[1]]
from sign_circuit import *
ST = _av[2:] or ["dig", "cmp"]
MODS = [k for k in os.environ.get("TRIG_M", "base,G50").split(",") if k == "base" or int(k[1:]) in GS]
NI = model.config.intermediate_size; I4 = lambda d: int("".join(map(str, d)))
MLP = lambda l: model.model.layers[l].mlp

# ------------------------------------------------------------------ Fourier classes on Z10 x Z10 and projectors in table space (100 cells)
CLS = ["const", "x", "y", "diff", "sum", "parity", "other"]
def fclass(k1, k2):
    if k1 == 0 and k2 == 0: return 0
    if k2 == 0: return 1
    if k1 == 0: return 2
    if k1 == 5 and k2 == 5: return 5
    if (k1 + k2) % 10 == 0: return 3
    if k1 == k2: return 4
    return 6
FC = torch.tensor([[fclass(a, b) for b in range(10)] for a in range(10)])
KG = lambda k: min(k, 10 - k)
XX, YY = torch.meshgrid(torch.arange(10), torch.arange(10), indexing="ij")          # integer grids
def proj(freqs, extra=None):
    """Orthogonal projector [100, 100] onto the real span of the waves at the given (k1, k2), plus optional extra templates [m, 100]."""
    ts = []
    for k1, k2 in freqs:
        ph = 2 * math.pi * ((k1 * XX + k2 * YY) % 10).double() / 10; ts += [torch.cos(ph).flatten(), torch.sin(ph).flatten()]          # phase reduced mod 10 in integers: no float drift
    if extra is not None: ts += [t.double().cpu() for t in extra]
    if not ts: return torch.zeros(100, 100, device=dev)
    M = torch.stack(ts).double(); U, S, _ = torch.linalg.svd(M.T, full_matrices=False); U = U[:, S > 1e-6 * S.max()]
    return (U @ U.T).float().to(dev)
ALLF = [(a, b) for a in range(10) for b in range(10)]
sel = lambda f: [(a, b) for a, b in ALLF if f(a, b)]
PJ = {"x": proj(sel(lambda a, b: fclass(a, b) == 1)), "y": proj(sel(lambda a, b: fclass(a, b) == 2)), "add": proj(sel(lambda a, b: fclass(a, b) in (1, 2))),
      "diff": proj(sel(lambda a, b: fclass(a, b) == 3)), "sum": proj(sel(lambda a, b: fclass(a, b) == 4)), "parity": proj([(5, 5)]),
      "diffpar": proj(sel(lambda a, b: fclass(a, b) in (3, 5))), "sumpar": proj(sel(lambda a, b: fclass(a, b) in (4, 5))), "other": proj(sel(lambda a, b: fclass(a, b) == 6)),
      "inter": proj(sel(lambda a, b: fclass(a, b) >= 3)), "all": proj(sel(lambda a, b: fclass(a, b) > 0))}
for k in range(1, 6):
    PJ[f"add_k{k}"] = proj(sel(lambda a, b: fclass(a, b) in (1, 2) and KG(a + b) == k))          # x-only or y-only at frequency group k (one of a, b is 0)
    PJ[f"diffpar_k{k}"] = proj(sel(lambda a, b: fclass(a, b) in (3, 5) and KG(a) == k))
    PJ[f"sumpar_k{k}"] = proj(sel(lambda a, b: fclass(a, b) in (4, 5) and KG(a) == k))
def ind(v):
    """Projector onto all functions of the integer table v [10, 10] (indicator templates)."""
    vals = sorted(set(v.flatten().tolist())); return proj([], extra=torch.stack([(v == u).float().flatten() for u in vals]).to(dev))
PJ["circ"] = ind((XX - YY) % 10); PJ["circs"] = ind((XX + YY) % 10); PJ["toep"] = ind(XX - YY); PJ["hank"] = ind(XX + YY)          # functions of x-y mod 10, x+y mod 10, x-y, x+y
for a_, b_ in (("add", "circ"), ("add", "toep"), ("add", "circs"), ("add", "hank")):
    M_ = torch.cat([PJ[a_], PJ[b_]], 1); U_, S_, _ = torch.linalg.svd(M_.double(), full_matrices=False); U_ = U_[:, S_ > 1e-6 * S_.max()]; PJ[f"{a_}+{b_}"] = (U_ @ U_.T).float()
_Pc = torch.full((100, 100), 0.01, device=dev)
for k_ in ("add+circ", "add+toep", "add+circs", "add+hank"): PJ["not " + k_] = PJ["all"] - (PJ[k_] - _Pc)          # the spans include the constant; take it out first
PSK = ["add", "circ", "circs", "toep", "hank", "add+circ", "add+toep", "add+circs", "add+hank", "inter"]
def pshare(A, B, n=False):
    """Split-half share of the (x, y) variance of tables A, B [E, 100, D] in each subspace of PSK; per column if n."""
    A = A - A.mean(1, keepdim=True); B = B - B.mean(1, keepdim=True); tot = (A * B).sum((0, 1)) if n else (A * B).sum()
    out = {}
    for k_ in PSK:
        v = (torch.einsum("ij,ejd->eid", PJ[k_], A) * B).sum((0, 1)); out[k_] = v / tot.clamp(min=1e-9) if n else R(v.sum() / tot, 4)
    return out
STEP = torch.sign(YY - XX).float().flatten().to(dev); STEP_I = STEP - PJ["add"] @ STEP - STEP.mean()          # sign(y - x) with its additive part removed: the pure interaction
g_ = PJ["diffpar"] @ STEP_I; PJ["circ_perp_step"] = PJ["diffpar"] - torch.outer(g_, g_) / (g_ @ g_)     # the circle without the one direction that is correlated with the step
_rg = torch.Generator().manual_seed(7); _R = PJ["inter"].cpu() @ torch.randn(100, 9, generator=_rg); PJ["rand9_inter"] = proj([], extra=_R.T.to(dev))
_rk = {k_: round(torch.trace(P_).item()) for k_, P_ in PJ.items()}
assert (_rk["x"], _rk["diff"], _rk["parity"], _rk["other"], _rk["inter"], _rk["all"], _rk["add+circ"], _rk["not add+circ"], _rk["diffpar_k5"], _rk["add_k5"]) == (9, 8, 1, 64, 81, 99, 28, 72, 1, 2), _rk
TEMPL = {"step_full": STEP - STEP.mean(), "step_inter": STEP_I}

def grids(T1, T2):
    """T1, T2 [E, 100, D] cell means from two halves. Fourier energy grids [10, 10]: of the mean (full) and the cross-spectrum of the halves (noise-free in expectation)."""
    A, B = T1.view(T1.shape[0], 10, 10, -1), T2.view(T2.shape[0], 10, 10, -1)
    A = A - A.mean((1, 2), keepdim=True); B = B - B.mean((1, 2), keepdim=True); M = (A + B) / 2
    FA, FB, FM = (torch.fft.fft2(t.double(), dim=(1, 2)) for t in (A, B, M))
    return (FM.abs().pow(2).sum((0, 3)) / 100).float(), ((FA * FB.conj()).real.sum((0, 3)) / 100).float()
def class_e(Gr):
    """Energy by class and by frequency group from a [10, 10] grid."""
    out = {c: R(Gr[FC == i].sum(), 5) for i, c in enumerate(CLS) if i > 0}
    for c, ci in (("x", 1), ("y", 2), ("diffpar", (3, 5)), ("sumpar", (4, 5)), ("other", 6)):
        ci = ci if isinstance(ci, tuple) else (ci,)
        out[c + "_by_k"] = [R(float(sum(float(Gr[a, b]) for a, b in ALLF if fclass(a, b) in ci and KG(a if fclass(a, b) != 2 else b) == k)), 5) for k in range(1, 6)]
    return out
def neuron_e(T1, T2):
    """Per-neuron cross-half Fourier energy [10, 10, D] (summed over E)."""
    A, B = T1.view(T1.shape[0], 10, 10, -1), T2.view(T2.shape[0], 10, 10, -1); A = A - A.mean((1, 2), keepdim=True); B = B - B.mean((1, 2), keepdim=True)
    FA, FB = torch.fft.fft2(A, dim=(1, 2)), torch.fft.fft2(B, dim=(1, 2)); return (FA * FB.conj()).real.sum(0) / 100

# ------------------------------------------------------------------ capture / edit hooks at one position
class Cap: pass
K = Cap(); K.pos = None; K.cell = None; K.store = None; K.edit_in = {}; K.edit_out = {}; K.layers = []
def install():
    hs = []
    for l in K.layers:
        m = MLP(l)
        def pre(mod_, args, l=l):
            x = args[0]
            if l in K.edit_in: x = x.clone(); x[:, K.pos] -= K.edit_in[l][K.cell]
            if K.store is not None: K.store[("in", l)] = x[:, K.pos].clone()
            return (x,) + tuple(args[1:])
        def post(mod_, args, o, l=l):
            if l in K.edit_out: o = o.clone(); o[:, K.pos] -= K.edit_out[l][K.cell]
            if K.store is not None: K.store[("out", l)] = o[:, K.pos].clone()
            return o
        hs += [m.register_forward_pre_hook(pre), m.register_forward_hook(post)]
        if K.store is not None:
            hs.append(m.gate_proj.register_forward_hook(lambda mod_, a, o, l=l: K.store.__setitem__(("gate", l), o[:, K.pos].clone())))
            hs.append(m.up_proj.register_forward_hook(lambda mod_, a, o, l=l: K.store.__setitem__(("up", l), o[:, K.pos].clone())))
            hs.append(m.down_proj.register_forward_pre_hook(lambda mod_, a, l=l: K.store.__setitem__(("act", l), a[0][:, K.pos].clone())))
    return hs
def run_batch(ids, pos, cell, store=False, hidden=()):
    """One forward. Returns the hidden state of the last layer at pos, and fills K.store (if store) with MLP quantities at pos for K.layers."""
    Tn = ids.shape[1]; C.mask = torch.full((Tn, Tn), float("-inf"), device=dev).triu(1)[None, None]; K.pos, K.cell = pos, cell; K.store = {} if store else None; hs = install()
    try: out = model.model(input_ids=ids, output_hidden_states=bool(hidden))
    finally:
        for h in hs: h.remove()
    if hidden:
        for li in hidden: K.store[("resid", li)] = out.hidden_states[li][:, pos].clone()
    return out.last_hidden_state[:, pos]
dig_logits = lambda h: h @ model.lm_head.weight[DIG].T

class Tab:
    """Cell sums by half: key -> [2, ncell, D]."""
    def __init__(s, ncell): s.S = {}; s.n = torch.zeros(2, ncell, device=dev); s.nc = ncell
    def add(s, store, cell, half):
        for h in (0, 1):
            m = half == h; c = cell[m]
            if h == 0: s.n[0].index_add_(0, c, torch.ones(len(c), device=dev))
            else: s.n[1].index_add_(0, c, torch.ones(len(c), device=dev))
            for k, v in store.items():
                if k not in s.S: s.S[k] = torch.zeros(2, s.nc, v.shape[-1], device=dev)
                s.S[k][h].index_add_(0, c, v[m].float())
    def mean(s, k):
        M = s.S[k] / s.n.clamp(min=1)[..., None]; return M[0], M[1], (s.S[k][0] + s.S[k][1]) / (s.n[0] + s.n[1]).clamp(min=1)[:, None]

def filt(M, P, E):
    """Part of the cell-mean table M [E * 100, D] in the class with projector P (applied per E block; the per-E mean is removed first)."""
    M3 = M.view(E, 100, -1); M3 = M3 - M3.mean(1, keepdim=True); return torch.einsum("ij,ejd->eid", P, M3).reshape(E * 100, -1)

# ================================================================== stage dig
def dig_rows(cond, nper, seed):
    rng = random.Random(seed); rows = []
    for e in (0, 1):
        for x in range(10):
            for y in range(10):
                for _ in range(nper):
                    while True:
                        u1, u2 = rng.randint(0, 9), rng.randint(0, 9)
                        if (int(u1 < u2) if cond != "add" else int(u1 + u2 >= 10)) == e: break
                    if cond == "add":
                        a = [rng.randint(1, 4), rng.randint(0, 9), x, u1]; b = [rng.randint(1, 4), rng.randint(0, 9), y, u2]; A, B = I4(a), I4(b); m = A + B; op = "+"
                    else:
                        l1 = rng.randint(1, 7); hi = [rng.randint(l1 + 2, 9), rng.randint(0, 9), x, u1]; lo = [l1, rng.randint(0, 9), y, u2]
                        a, b = (hi, lo) if cond == "sub_pos" else (lo, hi); A, B = I4(a), I4(b); m = abs(A - B); op = "-"
                    c = [int(t) for t in f"{m:04d}"]; assert 1000 <= m <= 9999 and c[2] == ((x - y - e) if op == "-" else (x + y + e)) % 10
                    r = row(A, B, op=op); r["neg"] = int(op == "-" and A < B); r["ans"] = ([MINUS] if r["neg"] else []) + [DIG[d] for d in c]
                    r.update(x=x, y=y, e=e, c3=c[2], cell=e * 100 + x * 10 + y); assert len(r["ids"]) == 24; rows.append(r)
    return rows
DL = list(range(15, 24))
def stage_dig():
    nper, nsub = (6, 1) if SMOKE else (30, 5)
    res = {"layers": DL, "classes": CLS, "nper": nper, "nsub": nsub, "models": {}}
    WU = model.lm_head.weight[DIG]
    for key in MODS:
        set_model(key); rk = {}
        for ci, cond in enumerate(["sub_pos", "sub_neg", "add"]):
            rows = dig_rows(cond, nper, 100 + ci); N = len(rows); neg = rows[0]["neg"]; P = 25 + neg
            ids = torch.tensor([r["ids"] + r["ans"][:-1] for r in rows], device=dev); cell = torch.tensor([r["cell"] for r in rows], device=dev)
            c3 = torch.tensor([r["c3"] for r in rows], device=dev); half = torch.arange(N, device=dev) % 2
            K.layers = DL; tab = Tab(200); acc = []
            for i in range(0, N, 500):
                s = slice(i, i + 500); h = run_batch(ids[s], P, cell[s], store=True, hidden=tuple(range(15, 24)))
                tab.add(K.store, cell[s], half[s]); acc.append(dig_logits(h).argmax(-1) == c3[s])
            acc = torch.cat(acc).float(); o = {"acc": R(acc.mean(), 4), "acc_by_e": [R(acc[torch.tensor([r["e"] == e for r in rows], device=dev)].mean(), 4) for e in (0, 1)], "grids": {}, "neurons": {}}
            log(f"dig {key} {cond}: acc digit 3 {o['acc']} by e {o['acc_by_e']}")
            # Fourier energy of every captured quantity
            for (q, l) in tab.S:
                A, B, M = tab.mean((q, l)); gf_, gc_ = grids(A.view(2, 100, -1), B.view(2, 100, -1))
                o["grids"][f"{q}{l}"] = {"full": TL(gf_, 4), "cross": TL(gc_, 4), "cls_full": class_e(gf_), "cls_cross": class_e(gc_), "pshare": pshare(A.view(2, 100, -1), B.view(2, 100, -1))}
                if q == "act":       # each neuron weighted by the squared norm of its output weights: energy of the neurons' contributions to the residual
                    wn = MLP(l).down_proj.weight.float().pow(2).sum(0); ne = neuron_e(A.view(2, 100, -1), B.view(2, 100, -1)); gw = (ne * wn).sum(-1)
                    o["grids"][f"actw{l}"] = {"cross": TL(gw, 4), "cls_cross": class_e(gw)}
                    if 16 <= l <= 22:          # per-neuron table for the top neurons
                        tot = ne[FC > 0].sum(0); imp = tot.clamp(min=0) * wn; top = imp.argsort(descending=True)[:100]
                        cls_n = torch.stack([ne[FC == i].sum(0) for i in range(1, 7)], 1)          # [D, 6]
                        kgrid = torch.tensor([[KG(a if fclass(a, b) != 2 else b) for b in range(10)] for a in range(10)])
                        def by_k(E_, classes):
                            return torch.stack([E_[(kgrid == k) & torch.isin(FC, torch.tensor(classes))].sum(0) for k in range(1, 6)], 1)
                        Ag, Bg, _ = tab.mean(("gate", l)); Au, Bu, _ = tab.mean(("up", l)); neg_ = neuron_e(Ag.view(2, 100, -1), Bg.view(2, 100, -1)); neu_ = neuron_e(Au.view(2, 100, -1), Bu.view(2, 100, -1))
                        o["neurons"][l] = {"top": top.tolist(), "imp": TL(imp[top], 4), "imp_share_top100": R(imp[top].sum() / imp.sum(), 4), "imp_share_top20": R(imp[top[:20]].sum() / imp.sum(), 4),
                                           "act_cls": TL(cls_n[top], 4), "act_diffpar_k": TL(by_k(ne, [3, 5])[top], 4), "act_sumpar_k": TL(by_k(ne, [4, 5])[top], 4), "act_add_k": TL(by_k(ne, [1, 2])[top], 4),
                                           "act_other_k": TL(by_k(ne, [6])[top], 4),
                                           "gate_cls": TL(torch.stack([neg_[FC == i].sum(0) for i in range(1, 7)], 1)[top], 4), "up_cls": TL(torch.stack([neu_[FC == i].sum(0) for i in range(1, 7)], 1)[top], 4),
                                           "gate_add_k": TL(by_k(neg_, [1, 2])[top], 4), "up_add_k": TL(by_k(neu_, [1, 2])[top], 4),
                                           "write_digits": TL((WU @ MLP(l).down_proj.weight[:, top].float()).T, 4),
                                           "all_weighted_cls": TL((cls_n * imp[:, None].clamp(min=0) / tot.clamp(min=1e-9)[:, None]).sum(0) / imp.clamp(min=0).sum(), 4)}
                        psn = pshare(A.view(2, 100, -1), B.view(2, 100, -1), n=True); o["neurons"][l]["psk"] = PSK
                        o["neurons"][l]["act_pshare"] = TL(torch.stack([psn[k_][top] for k_ in PSK], 1), 4)
                        o["neurons"][l]["all_weighted_pshare"] = {k_: R((psn[k_] * imp.clamp(min=0)).sum() / imp.clamp(min=0).sum(), 4) for k_ in PSK}
                        del neg_, neu_
                    del ne
            # causal tests on a subset (nsub prompts per cell)
            sub = torch.tensor([i for i, r in enumerate(rows) if (i % nper) < nsub], device=dev); idsb, cellb, c3b = ids[sub], cell[sub], c3[sub]
            means = {(q, l): tab.mean((q, l))[2] for (q, l) in tab.S if q in ("in", "out")}
            K.layers = DL
            def run_edit(edit_in=None, edit_out=None, watch=None):
                K.edit_in = edit_in or {}; K.edit_out = edit_out or {}; ok = []; mg = []; W = {}
                try:
                    for i in range(0, len(sub), 500):
                        s = slice(i, i + 500); h = run_batch(idsb[s], P, cellb[s], store=watch is not None); dl_ = dig_logits(h); ok.append(dl_.argmax(-1) == c3b[s])
                        g = dl_.gather(1, c3b[s, None])[:, 0]; mg.append(g - dl_.scatter(1, c3b[s, None], float("-inf")).max(-1).values)
                        if watch is not None:
                            for l in watch: W.setdefault(l, []).append(K.store[("out", l)])
                finally: K.edit_in = {}; K.edit_out = {}
                out = [R(torch.cat(ok).float().mean(), 4), R(torch.cat(mg).mean(), 3)]
                if watch is not None: out.append({l: torch.cat(v) for l, v in W.items()})
                return out
            base_ = run_edit(watch=DL); o["sub_acc"] = base_[:2]; Wb = base_[2]
            cpart = "diffpar" if cond != "add" else "sumpar"
            def cpart_ratio(Wa, l):          # how much of MLP l's own c-function part survives (cell means over the subset)
                Mb = cellmeans(Wb[l], cellb, 200)[0]; Ma = cellmeans(Wa[l], cellb, 200)[0]; pb = filt(Mb, PJ[cpart], 2); pa = filt(Ma, PJ[cpart], 2)
                return R((pa * pb).sum() / (pb * pb).sum(), 3)
            # (1) remove a frequency class from the output of each MLP alone, and of all of 16-22 together
            keep = "add+circ" if cond != "add" else "add+circs"; keept = "add+toep" if cond != "add" else "add+hank"
            oc = ["all", "add", "x", "y", "diffpar", "sumpar", "diff", "sum", "parity", "other", "not " + keep, "not " + keept]; o["out_ablate"] = {}
            for l in list(range(16, 23)) + ["16-22", "17-22"]:
                ls = [l] if isinstance(l, int) else list(range(int(l[:2]), 23))
                for c in oc + ([f"{cpart}_k{k}" for k in range(1, 6)] if not isinstance(l, int) else []):
                    o["out_ablate"][f"{l}|{c}"] = run_edit(edit_out={li: filt(means[("out", li)], PJ[c], 2) for li in ls})
            # (2) remove a frequency class from the input of each MLP (does the MLP need x and y as separate waves?) and measure the digit and the MLP's own c-part
            ic = ["all", "add", "x", "y", cpart, "other", "not " + keep, "not " + keept] + [f"add_k{k}" for k in range(1, 6)]; o["in_ablate"] = {}
            for l in range(16, 23):
                for c in ic:
                    r_ = run_edit(edit_in={l: filt(means[("in", l)], PJ[c], 2)}, watch=[l]); o["in_ablate"][f"{l}|{c}"] = r_[:2] + [cpart_ratio(r_[2], l)]
            log(f"dig {key} {cond}: subset acc {o['sub_acc']}; out 16-22 remove {cpart}: {o['out_ablate']['16-22|' + cpart]}, add: {o['out_ablate']['16-22|add']}, other: {o['out_ablate']['16-22|other']}; "
                f"k: {[o['out_ablate'][f'16-22|{cpart}_k{k}'][0] for k in range(1, 6)]}; keep only {keep}: {o['out_ablate']['16-22|not ' + keep]}, only {keept}: {o['out_ablate']['16-22|not ' + keept]}")
            rk[cond] = o; del tab, means, Wb; torch.cuda.empty_cache()
        res["models"][key] = rk; dump("trig_dig", res)

# ================================================================== stage cmp
def cmp_grid_rows(k, nper, seed):
    rng = random.Random(seed); rows = []
    for x in range(10):
        for y in range(10):
            for _ in range(nper):
                a = [rng.randint(1, 9)] + [rng.randint(0, 9) for _ in range(3)]; b = a[:k - 1] + [y] + [rng.randint(0, 9) for _ in range(4 - k)]; a[k - 1] = x
                if k == 1 and (x == 0 or y == 0): a[0] = max(a[0], 1)
                r = row(I4(a), I4(b), op="-"); r.update(x=x, y=y, cell=x * 10 + y); assert len(r["ids"]) == 24; rows.append(r)
    return rows
CL = list(range(8, 13))
def stage_cmp():
    nper, nsub = (8, 2) if SMOKE else (40, 10)
    res = {"layers": CL, "classes": CLS, "nper": nper, "nsub": nsub, "models": {}}
    for key in MODS:
        set_model(key); rk = {}
        for k in (2, 3):
            rows = cmp_grid_rows(k, nper, 300 + k); N = len(rows); pk = 10 + k
            ids = torch.tensor([r["ids"] for r in rows], device=dev); cell = torch.tensor([r["cell"] for r in rows], device=dev); half = torch.arange(N, device=dev) % 2
            X = torch.tensor([r["x"] for r in rows], device=dev); Y = torch.tensor([r["y"] for r in rows], device=dev)
            K.layers = CL; tab = Tab(100); LDs = []
            for i in range(0, N, 500):
                s = slice(i, i + 500); Tn = 24; C.mask = torch.full((Tn, Tn), float("-inf"), device=dev).triu(1)[None, None]; K.pos, K.cell = pk, cell[s]; K.store = {}; hs = install()
                try: out = model.model(input_ids=ids[s], output_hidden_states=True)
                finally:
                    for h_ in hs: h_.remove()
                for li in range(8, 14): K.store[("resid", li)] = out.hidden_states[li][:, pk].clone()
                tab.add(K.store, cell[s], half[s]); LDs.append(ld(model.lm_head(out.last_hidden_state[:, -1])))
            LD = torch.cat(LDs); up_, dn_ = Y > X, Y < X
            o = {"ld_gap": R(LD[up_].mean() - LD[dn_].mean(), 3), "auc": None, "grids": {}, "step": {}}
            # Fourier energy grids and the step written by each component
            for (q, l) in tab.S:
                A, B, M = tab.mean((q, l)); gf_, gc_ = grids(A[None], B[None]); o["grids"][f"{q}{l}"] = {"full": TL(gf_, 4), "cross": TL(gc_, 4), "cls_full": class_e(gf_), "cls_cross": class_e(gc_), "pshare": pshare(A[None], B[None])}
                if q in ("out", "resid"):
                    Mc = M - M.mean(0); v = TEMPL["step_inter"] @ Mc / (TEMPL["step_inter"] @ TEMPL["step_inter"]); o["step"][f"{q}{l}"] = {"amp": R(v.norm(), 4), "share_of_inter": R((TEMPL["step_inter"] @ Mc).pow(2).sum() / (TEMPL["step_inter"] @ TEMPL["step_inter"]) / (PJ["inter"] @ Mc).pow(2).sum(), 4)}
                if q == "act":
                    wn = MLP(l).down_proj.weight.float().pow(2).sum(0); ne = neuron_e(A[None], B[None]); gw = (ne * wn).sum(-1); o["grids"][f"actw{l}"] = {"cross": TL(gw, 4), "cls_cross": class_e(gw)}; del ne
            # causal: remove classes from the input of MLPs 9, 10, 11 (alone and together) at b_k
            sub = torch.tensor([i for i, r in enumerate(rows) if (i % nper) < nsub], device=dev); idsb, cellb = ids[sub], cell[sub]; upb, dnb = up_[sub], dn_[sub]
            means = {l: tab.mean(("in", l))[2] for l in CL}; vref = {}
            def run_edit(edit_in):
                K.edit_in = edit_in; W = {}; L_ = []
                try:
                    for i in range(0, len(sub), 500):
                        s = slice(i, i + 500); C.mask = torch.full((24, 24), float("-inf"), device=dev).triu(1)[None, None]; K.pos, K.cell = pk, cellb[s]; K.store = {}; hs = install()
                        try: out = model.model(input_ids=idsb[s], output_hidden_states=True)
                        finally:
                            for h_ in hs: h_.remove()
                        for l in CL: W.setdefault(("out", l), []).append(K.store[("out", l)])
                        W.setdefault(("resid", 12), []).append(out.hidden_states[12][:, pk]); L_.append(ld(model.lm_head(out.last_hidden_state[:, -1])))
                finally: K.edit_in = {}
                L_ = torch.cat(L_); st = {}
                for kk, v in W.items():
                    Mc = cellmeans(torch.cat(v), cellb, 100)[0]; Mc = Mc - Mc.mean(0); st[kk] = TEMPL["step_inter"] @ Mc / (TEMPL["step_inter"] @ TEMPL["step_inter"])
                return L_[upb].mean() - L_[dnb].mean(), st
            g0, s0 = run_edit({}); o["sub_ld_gap"] = R(g0, 3); o["ablate"] = {}
            rat = lambda st, kk: R((st[kk] @ s0[kk]) / (s0[kk] @ s0[kk]), 3)
            for ls in ([9], [10], [11], [10, 11], [9, 10, 11]):
                for c in ["diffpar", "circ_perp_step", "rand9_inter", "x", "y", "add", "other", "inter", "all", "not add+circ", "not add+toep"]:
                    g, st = run_edit({l: filt(means[l], PJ[c], 1) for l in ls})
                    o["ablate"][f"{'+'.join(map(str, ls))}|{c}"] = {"ld_gap": R(g / g0, 3), "step_mlp": {l: rat(st, ("out", l)) for l in CL if l >= min(ls)}, "step_resid12": rat(st, ("resid", 12))}
            log(f"cmp {key} k={k}: LD gap {o['ld_gap']}; remove circle from MLP 10+11 input: {o['ablate']['10+11|diffpar']}; a_k identity: {o['ablate']['10+11|x']}; random 9: {o['ablate']['10+11|rand9_inter']}")
            rk[k] = o; del tab; torch.cuda.empty_cache()
        res["models"][key] = rk; dump("trig_cmp", res)
    # the same class shares for ideal templates (computed on the grid, no model)
    res["templates"] = {}
    for nm, t in {"step sign(y-x)": STEP, "equal": (YY == XX).float().flatten().to(dev), "(y-x) mod 10 one-hot": None, "y-x linear": (YY - XX).float().flatten().to(dev)}.items():
        if t is None:
            T_ = torch.stack([(((YY - XX) % 10) == r).float().flatten() for r in range(10)], 1).to(dev)
        else: T_ = t[:, None]
        gf_, _ = grids(T_[None], T_[None]); res["templates"][nm] = {**class_e(gf_), "pshare": pshare(T_[None], T_[None])}
    dump("trig_cmp", res)

for st in ST:
    log("=== stage", st); {"dig": stage_dig, "cmp": stage_cmp}[st](); set_model("base")
log("ALL DONE")
