"""Hand-made wiring for Qwen2.5-0.5B: a column calculator written directly into the weights, whose result is handed to the model's own
clock. No training: every number below is chosen by hand, or read off the model (class means, scales). The result is an ordinary
Qwen2 checkpoint.

   tokens   what is  8 1 6   -   4 3 5 8 6 <|im_end|> ... The answer is _  -  4 2 ...
                     └──┬──┘   └────┬────┘       T                     P0 P1 P2
   layer 3   seven "k tokens back" heads: every token sees the digits just before it
   layer 6   T (first token after the second number) fetches the first number from the operator
   layer 7-8 both numbers become clean digits, lined up by place
   layer 9   per place: x+y, or x-y, or all products x_i*y_j with i+j = place; (for / the long division starts here)
   layer 10-11  *  pass tens to the next place, twice      -  find the first unequal place, put the larger number on top
   layer 12-13  look-ahead carry: every place sees ALL places to its right (9s are passed through)
   layer 9-17   /  long division, one quotient digit per layer (two layers re-round the remainder)
   layer 18-21  mod 10, find the first non-zero digit, line up from the left, add "-" and "."
   layer 22  P_j fetches symbol j and turns the model's clock to it

Only gains, thresholds and ANDs are used. A SwiGLU neuron is silu(g.x) * (u.x): with a large g the first factor is a ramp, two ramps
make a step, and a ramp times a value multiplies. x is divided by its rms, so no absolute size survives; every stage
therefore writes a reference "1" beside its values and compares with that."""
import sys
sys.path.insert(0, "/work/climb")
from desk import *
torch.set_grad_enabled(False); torch.set_float32_matmul_precision("highest"); torch.backends.cuda.matmul.allow_tf32 = False      # full 32-bit products: the registers need them
OPS = "+-*/"; NP = 7                                                                    # places
B_ = 1e5; BIG = 1e4; GROW = 2.5; LOUD = 1e10; SOFT = 10.0; BAL = 1000.0
# GROW: each stage speaks this much louder than the one before.  BAL: ballast, a constant that is large beside every value, so that the rms (and with it
# the size of the next stage) hardly depends on the question.  HUSH(l): weight of the "not here" constant. T is loud and does not feel it, all other tokens are silenced
def HUSH(l): return 1e9 if l == 7 else 3e13 * GROW ** (l - 8)
class Net:
    def __init__(self, W0, room, clean=36):
        self.W = {k: v.clone() for k, v in W0.items()}; self.W0 = W0; o = room["chan"].argsort().tolist(); self.pool = o[clean:700]; self.cpool = o[:clean]; self.c = {}; self.imp = room["imp"].to(dev); self.used = {l: 0 for l in range(24)}; self.order = {l: self.imp[l].argsort().tolist() for l in range(24)}; self.mine = {l: [] for l in range(24)}
    def clean(self, *names):
        for n in names: self.c[n] = self.cpool.pop(0)
    def loud(self, *names):
        for n in names: self.c[n] = self.pool.pop(0)
    def clear_channels(self, upto):
        cs = list(set(self.c.values())); self.W["embed_tokens.weight"][:, cs] = 0
        for l in range(upto + 1):
            self.W[f"layers.{l}.self_attn.o_proj.weight"][cs] = 0
            if l < upto: self.W[f"layers.{l}.mlp.down_proj.weight"][cs] = 0
        for l in range(24): self.W[f"layers.{l}.self_attn.o_proj.weight"][self.c["ONE"]] = 0; self.W[f"layers.{l}.mlp.down_proj.weight"][self.c["ONE"]] = 0
    def neuron(self, l, gate, read, write, b=B_):
        i = self.order[l][self.used[l]]; self.used[l] += 1; self.mine[l].append(i); p = f"layers.{l}.mlp."; w = self.W[f"layers.{l}.post_attention_layernorm.weight"]
        gate = dict(gate)
        if l >= 7: gate = {k: v * (GROW ** max(0, l - 9) if k[:2] == "OT" else 1.0) for k, v in gate.items()}; gate["ONE"] = gate.get("ONE", 0) - HUSH(l) / b
        for n, d, k in (("gate_proj", gate, b), ("up_proj", read, 1.0)):
            m = self.W[p + n + ".weight"]; m[i] = 0
            for r, v in d.items(): m[i, self.c[r]] += k * v / w[self.c[r]]
        m = self.W[p + "down_proj.weight"]; m[:, i] = 0
        for r, v in write.items(): m[self.c[r], i] += v
    def ramp(self, l, z, lo, hi, ref, read, write, pen=(), pw=BIG, b=B_):
        """write * (0 below lo, 1 above hi, straight in between), in units of ref; pen: registers that switch it off"""
        for t, s in ((lo, 1.0), (hi, -1.0)):
            g = dict(z); g[ref] = g.get(ref, 0) - t
            for p in pen: g[p] = g.get(p, 0) - pw
            self.neuron(l, g, read, {k: s * v / (hi - lo) * B_ / b for k, v in write.items()}, b)
    def stairs(self, l, zs, lo, hi, ref, outs, pen=()):
        """many steps at once. outs: [(read, write, copies)]; copies at slightly different sizes average out the rounding errors of 32-bit sums"""
        for rd, wr, m in outs:
            for c in range(m):
                for z in zs: self.ramp(l, z, lo, hi, ref, rd, {k: v / m for k, v in wr.items()}, pen=pen, b=B_ * 1.07 ** c)
    def keep(self, l, ref, moves, pen=()):
        """copy registers (times ref): moves = [(read dict, write dict)]"""
        for rd, wr in moves: g = {ref: 1000.0}; g.update({p: -BIG for p in pen}); self.neuron(l, g, rd, {k: v / 1000 for k, v in wr.items()})     # 1000: so that HUSH hardly changes the size
    def scale(self, l, f):
        self.W[f"layers.{l}.mlp.down_proj.weight"][:, self.mine[l]] *= f
    # ---- attention: one KV group (7 heads) is taken over
    def group(self, l, g):
        p = f"layers.{l}.self_attn."; self.W[p + "o_proj.weight"][:, g * 448:(g + 1) * 448] = 0
        for n, a, b in (("q_proj", g * 448, (g + 1) * 448), ("k_proj", g * 64, (g + 1) * 64), ("v_proj", g * 64, (g + 1) * 64)): self.W[p + n + ".weight"][a:b] = 0; self.W[p + n + ".bias"][a:b] = 0
    def rd(self, l, r): return 1.0 / self.W[f"layers.{l}.input_layernorm.weight"][self.c[r]]
    def offsets(self, l, g, A=30.0, pairs=16):
        p = f"layers.{l}.self_attn."; f = 1.0 / (1e6 ** (torch.arange(0, 64, 2, device=dev).float() / 64)); ix = torch.arange(pairs, device=dev)
        self.W[p + "k_proj.bias"][g * 64 + ix] = A
        for h in range(7): q = g * 448 + h * 64; d = h + 1; self.W[p + "q_proj.bias"][q + ix] = A * torch.cos(f[ix] * d); self.W[p + "q_proj.bias"][q + 32 + ix] = -A * torch.sin(f[ix] * d)
ID = {}
def token_sets(tok):
    t = lambda s: tok(s, add_special_tokens=False)["input_ids"]
    for d in range(10): ID[str(d)] = t(str(d))
    for o in OPS: ID[o] = sum([t(x) for x in (o, " " + o)], []); assert len(ID[o]) == 2, o
    ID["is"] = t(" is"); ID["answer"] = t(" answer"); ID["."] = t("."); ID["neg"] = t("-")
def tpos(ids):
    """index of T: the token after the second number; and of the operator"""
    out = []
    dg = {ID[str(d)][0] for d in range(10)}; op = {x for o in OPS for x in ID[o]}
    for r in ids.tolist():
        p = next(i for i in range(1, len(r)) if r[i] in op and r[i - 1] in dg); q = next(i for i in range(p + 1, len(r)) if r[i - 1] in dg and r[i] not in dg); out.append((p, q))
    return torch.tensor(out, device=dev)
def look(net, ids, l, names, at=1, point="resid"):
    """registers after layer l at T (at=1) or at the operator (at=0)"""
    t = tpos(ids)[:, at]; o = {}
    def hook(p, k, x):
        if p == point and k == l: o["x"] = x[torch.arange(len(x)), t]
        return x
    forward(net.W, ids, hook=hook); x = o["x"]; return {n: x[:, net.c[n]] for n in names}, x
def build(tok, W0, room, cal, codes=None, kappa=3.0, upto=21, L=(3, 6, 18, 22), quiet=False):
    """cal: calibration questions (training file). codes: [12, 896] what to write for 0-9, '-', '.' at the answer positions."""
    token_sets(tok); ids, kind, n = encode(tok, cal); ids = ids.to(dev); N = Net(W0, room); la, lb, l2, lg = L; e0 = 1e-3; big = set()
    def h0(p_, l_, z):                                                                    # channels that are huge on the first token are left alone
        if p_ == "resid" and l_ >= la: a = z[:, 0].mean(0); big.update((a.abs() > 3 * a.pow(2).mean().sqrt()).nonzero()[:, 0].tolist())
        return z
    forward(W0, ids[:20], hook=h0); N.pool = [c for c in N.pool if c not in big]; N.cpool = [c for c in N.cpool if c not in big]
    say = (lambda *a: None) if quiet else (lambda *a: print(*a, flush=True))
    V, D, X = [[f"{p}{k}" for k in range(1, 8)] for p in ("V", "D", "N")]
    N.clean("ONE", "VAL", "DIG", "IS", "ANS", *["OP" + o for o in OPS], *V, *D, *X, "ANS1", *["RO" + o for o in OPS]); N.clear_channels(lb + 1)
    E = N.W["embed_tokens.weight"]; E[:, N.c["ONE"]] = e0
    for d in range(10): E[ID[str(d)], N.c["DIG"]] = e0; E[ID[str(d)], N.c["VAL"]] = e0 * d
    for o in OPS: E[ID[o], N.c["OP" + o]] = e0
    E[ID["is"], N.c["IS"]] = e0; E[ID["answer"], N.c["ANS"]] = e0
    # ---- layer 3: look back 1 to 7 tokens
    N.group(la, 1); N.offsets(la, 1); p = f"layers.{la}.self_attn."
    for j, rd in enumerate(({"VAL": 1}, {"DIG": 1}, {"ONE": 1, "DIG": -1}, {"ANS": 1})):
        for r, v in rd.items(): N.W[p + "v_proj.weight"][64 + j, N.c[r]] = v * N.rd(la, r)
    for h in range(7):
        for j, r in enumerate((V[h], D[h], X[h]) + (("ANS1",) if h == 0 else ())): N.W[p + "o_proj.weight"][N.c[r], 448 + 64 * h + j] = 1.0
    # the operator of a sum: an operator token right after a digit. At it, digits that belong to an earlier number are struck out
    N.loud("MK")
    for o in OPS: N.ramp(la, {"OP" + o: 1}, 0.25, 0.75, "ONE", {"ONE": 1}, {"RO" + o: 1.0}, pen=("N1",), pw=SOFT)
    for k in range(2, 8): N.neuron(la, {**{x: 1.0 for x in X[:k - 1]}, **{"OP" + o: 100.0 for o in OPS}, "ONE": -100.0}, {D[k - 1]: 1.0}, {V[k - 1]: -10.0})
    N.neuron(la, {"IS": 1.0}, {"ANS1": 1.0}, {"MK": 1.0})
    def size(l, names, at=1): v, x = look(N, ids, l, names, at); return {k: a.abs().median().item() for k, a in v.items()}, x
    s, x = size(la, ["RO" + o for o in OPS], 0); f = e0 / max(v for v in [look(N, ids, la, ["RO" + o for o in OPS], 0)[0]["RO" + o].max().item() for o in OPS]); N.scale(la, f)
    mk = {}; mi = N.mine[la][-1]; m = N.W[f"layers.{la}.mlp.down_proj.weight"]
    def hk(p_, l_, z):
        if p_ == "resid" and l_ == la: mk[len(mk)] = z[..., N.c["MK"]].clone(); mk["r"] = z[:, 5:].float().pow(2).mean().sqrt().item()
        return z
    forward(N.W, ids[:50], hook=hk); w = m[:, mi].clone(); m[:, mi] = 0; forward(N.W, ids[:50], hook=hk); m[:, mi] = w; a, b = [v for k, v in mk.items() if k != "r"]; mk["v"] = (a - b).abs().max().item(); m[:, mi] *= 1000 * mk["r"] / mk["v"]; say(f"layer {la}: marker size {mk['v']:.3g}, rms {mk['r']:.3g}")
    # ---- layer 6: fetch the first number from the operator
    aV, aD, aR = [[f"a{x}" for x in y] for y in (V, D, ["RO" + o for o in OPS])]; N.loud(*aV, *aD, *aR, "BAL", "BAL2"); N.group(lb, 0); p = f"layers.{lb}.self_attn."
    _, x = look(N, ids, lb - 1, ["ONE"], 0); so = 1 / x.pow(2).mean(1).sqrt().median().item(); u = 1 / (e0 * so)                # u: size of a clean 1 at the operator
    ds = look(N, ids, lb - 1, ["D1"], 0)[0]["D1"].median().item() * so
    for r in ["RO" + o for o in OPS]: N.W[p + "k_proj.weight"][31, N.c[r]] = 80 * u * N.rd(lb, r)
    # a non-digit right after a digit asks for an operator (T does; 24 x 80); all others look at token 0, where the values are zero (20 x 20)
    def idle(l):
        """token 0 is known by one huge channel of the model: give it the key 20 in dimension 30"""
        st = {}
        def h0(p_, l_, z):
            if p_ == "resid" and l_ == l - 1: st["x"] = z[:, 0].mean(0)
            return z
        forward(N.W, ids[:50], hook=h0); z0 = st["x"] / st["x"].pow(2).mean().sqrt(); b = z0.abs().argmax().item(); say(f"layer {l}: token 0 has channel {b} = {z0[b]:.1f} after the norm"); N.W[f"layers.{l}.self_attn.k_proj.weight"][30, b] = 20 / z0[b] / N.W[f"layers.{l}.input_layernorm.weight"][b]
    N.W[p + "q_proj.weight"][31, N.c["D1"]] = 40 / ds * N.rd(lb, "D1"); N.W[p + "q_proj.weight"][31, N.c["DIG"]] = -60 * u * N.rd(lb, "DIG"); N.W[p + "q_proj.bias"][30] = 20.0; idle(lb)
    sg = x.pow(2).mean(1).sqrt().median().item(); unit = 3000 * sg
    for j, (r, o, sc) in enumerate([(a, b, 1 / ds) for a, b in zip(V + D, aV + aD)] + [(a, b, u) for a, b in zip(["RO" + o for o in OPS], aR)]): N.W[p + "v_proj.weight"][j, N.c[r]] = sc * N.rd(lb, r); N.W[p + "o_proj.weight"][N.c[o], j] = unit; N.W[p + "o_proj.weight"][N.c["BAL"], j] = 30 * unit * (o in aR)
    # is this T? a first number was found, a digit just before, not itself a digit or the operator
    N.loud("TB"); one = unit / e0
    N.ramp(lb, {r: 1.0 / one for r in aR}, 0.3, 0.5, "ONE", {"ONE": 1}, {"TB": 1.0}, pen=("N1", "DIG", *["RO" + o for o in OPS]), pw=SOFT, b=1e10)
    def raw(l, ref, at=1):
        """size of what our own neurons of layer l write into ref (the LM's noise in that channel is subtracted)"""
        m = N.W[f"layers.{l}.mlp.down_proj.weight"]; a = look(N, ids, l, [ref], at)[0][ref].double(); keep = m[:, N.mine[l]].clone(); m[:, N.mine[l]] = 0; b = look(N, ids, l, [ref], at)[0][ref].double(); m[:, N.mine[l]] = keep; return (a - b).abs()
    def tune(l, ref, grow=GROW):
        nonlocal U
        U *= grow
        for _ in range(2): N.scale(l, U / raw(l, ref).median().item())
        v = raw(l, ref) / U; say(f"layer {l}: {len(N.mine[l])} neurons, reference {v.min().item():.2f} to {v.max().item():.2f} of its nominal size")
    def ballast(l, ref): N.keep(l, ref, [({ref: 1}, {"BAL2": BAL})])        # a second channel than the ballast of layers 6 and 7, which the operator token also carries: BAL2 is what the answer heads look for
    U = LOUD * sg; tune(lb, "TB", 1.0)
    # ---- layer 7: loud copies, at T only (T flag times value)
    lc = lb + 1; A, B = [[f"{q}{k}" for k in range(NP)] for q in "AB"]; OT = ["OT" + o for o in OPS]; no = lambda *keep: tuple("OT" + o for o in OPS if o not in keep); cp = {r: "b" + r for r in V + D + X + aV + aD + aR}; N.loud("r7", *cp.values())
    d1 = look(N, ids, lb, ["D1"])[0]["D1"].median().item()
    for r, w in cp.items(): N.neuron(lc, {"TB": 1}, {r: 1.0}, {w: 1 / unit if r in aV + aD + aR else 1 / d1})
    N.neuron(lc, {"TB": 1}, {"ONE": 1.0}, {"r7": 1 / e0, "BAL": BAL / e0}); tune(lc, "r7", 1.0)
    # ---- layer 8: clean digits, lined up by place; which operator; for "/" also the first remainder S and the divisor b
    N.loud(*A, *B, *OT, "r8", "S8", "b8"); bX = ["b" + x for x in X]
    def digit(V_, D_, write, pen=()):
        for j in range(1, 10): N.ramp(8, {V_: 1, D_: -(j - 0.5)}, 0.1, 0.3, "r7", {"r7": 1}, write, pen=pen, pw=30.0)
    for k in range(NP):
        digit("b" + aV[k], "b" + aD[k], {A[k]: 1.0, **({"S8": 1.0} if k == NP - 1 else {})}); digit("b" + V[k], "b" + D[k], {B[k]: 1.0, **({"b8": 10.0 ** k} if k < 3 else {})}, bX[:k])
    for o in OPS: N.ramp(8, {"baRO" + o: 1}, 0.3, 0.6, "r7", {"r7": 1}, {"OT" + o: 1.0})
    N.keep(8, "r7", [({"r7": 1}, {"r8": 1})]); ballast(8, "r7"); tune(8, "r8")
    # ---- layer 9: columns
    C = lambda l: [f"C{l}_{k}" for k in range(NP)]; N.loud(*sum([C(l) for l in range(9, 18)], []), *[f"r{l}" for l in range(9, 22)], "TS", *[f"NEG{l}" for l in range(11, 19)], *[f"G{k}" for k in range(NP)]); mx = [8, 16, 24, 24, 24, 16, 9]
    for l in range(9, 18): N.keep(l, f"r{l - 1}", [({f"r{l - 1}": 1}, {f"r{l}": 1})]); ballast(l, f"r{l - 1}")
    for k in range(NP):
        N.neuron(9, {A[k]: 1000, **{q: -BIG for q in no("+", "-")}}, {"r8": 1}, {C(9)[k]: 1e-3})
        for o, s_ in (("+", 1.0), ("-", -1.0)): N.neuron(9, {B[k]: 1000, **{q: -BIG for q in no(o)}}, {"r8": 1}, {C(9)[k]: s_ * 1e-3})
        for j in range(NP - k): N.neuron(9, {A[k]: 1000, **{q: -BIG for q in no("*")}}, {B[j]: 1}, {C(9)[k + j]: 1e-3})
    # ---- + * : tens go to the next place (layers 10, 11).  - : first unequal place decides who is larger (10), larger one on top (11)
    for l, top in ((10, mx), (11, [3] * NP)):
        r = f"r{l - 1}"
        for k in range(NP):
            N.keep(l, r, [({C(l - 1)[k]: 1}, {C(l)[k]: 1})], pen=no("+", "*") if l == 11 else no("+", "*", "-"))
            for t in range(1, top[k] + 1): N.ramp(l, {C(l - 1)[k]: 1}, 10 * t - 0.75, 10 * t - 0.25, r, {r: 1}, {C(l)[k]: -10.0, **({C(l)[k + 1]: 1.0} if k + 1 < NP else {})}, pen=no("+", "*"))
    for k in range(NP):
        N.ramp(10, {C(9)[k]: 1}, -1, 1, "r9", {"r9": 1}, {"TS": 2.0 * 3 ** k}, pen=no("-"))
        for z, rd in (((1, -0.75, -0.25), 1.0), ((-1, 0.25, 0.75), -1.0)): N.ramp(11, {"TS": z[0]}, z[1], z[2], "r10", {C(10)[k]: rd}, {C(11)[k]: 1.0}, pen=no("-"))
    N.keep(10, "r9", [({"r9": -sum(3.0 ** k for k in range(NP))}, {"TS": 1})], pen=no("-")); N.ramp(11, {"TS": -1}, 0.25, 0.75, "r10", {"r10": 1}, {"NEG11": 1.0}, pen=no("-"))
    # ---- look-ahead carry: G_k = sum over ALL lower places i of 3^i * (+1 makes a carry, 0 passes it on, -1 stops it)
    for k in range(NP):
        N.keep(12, "r11", [({C(11)[k]: 1}, {C(12)[k]: 1})], pen=("OT/",)); w = {f"G{j}": 2.0 * 3 ** k for j in range(k + 1, NP)}; c = {f"G{j}": -(3.0 ** k) for j in range(k + 1, NP)}
        if w: N.ramp(12, {C(11)[k]: 1}, 8, 10, "r11", {"r11": 1}, w, pen=no("+", "*")); N.ramp(12, {C(11)[k]: -1}, -1, 1, "r11", {"r11": 1}, w, pen=no("-")); N.keep(12, "r11", [({"r11": 1}, c)], pen=no("+", "*", "-"))
        N.keep(13, "r12", [({C(12)[k]: 1}, {C(13)[k]: 1})], pen=("OT/",)); N.keep(13, "r12", [({"r12": 10}, {C(13)[k]: 1})], pen=no("-"))
        if k: N.ramp(13, {f"G{k}": 1}, 0.25, 0.75, "r12", {"r12": 1}, {C(13)[k]: 1.0}, pen=no("+", "*")); N.ramp(13, {f"G{k}": 1}, 0.25, 0.75, "r12", {"r12": 1}, {C(13)[k]: -1.0}, pen=no("-"))
        for l in range(14, 18): N.keep(l, f"r{l - 1}", [({C(l - 1)[k]: 1}, {C(l)[k]: 1})], pen=("OT/",))
    for l in range(12, 19): N.keep(l, f"r{l - 1}", [({f"NEG{l - 1}": 1}, {f"NEG{l}": 1})], pen=no("-"))
    # ---- / : long division. S = 10 * remainder + next digit; quotient digit = number of j in 1..9 with S >= j * b
    steps = {9: 6, 10: 5, 11: 4, 13: 3, 14: 2, 16: 1, 17: 0}; nd = no("/"); q_at = {}
    for l in range(9, 18):
        r = f"r{l - 1}"; left = [k for k in range(NP) if k < (min(v for a, v in steps.items() if a <= l))]
        N.loud(f"S{l}", f"b{l}", *[f"a{l}_{k}" for k in left]); old = lambda k: A[k] if l == 9 else f"a{l - 1}_{k}"
        N.keep(l, r, [({f"b{l - 1}": 1}, {f"b{l}": 1})] + [({old(k): 1}, {f"a{l}_{k}": 1}) for k in left], pen=nd)
        if l in steps:
            k = steps[l]; snap = (l + 1) not in steps; m = 1.0 if snap else 10.0; N.loud(f"q{k}"); q_at[k] = l
            N.keep(l, r, [({f"S{l - 1}": m, **({} if snap else {old(k - 1): 1.0})}, {f"S{l}": 1})], pen=nd)
            N.stairs(l, [{f"S{l - 1}": 1, f"b{l - 1}": -j} for j in range(1, 10)], -0.75, -0.25, r, [({f"b{l - 1}": 1}, {f"S{l}": -m}, 8 if l in (10, 13, 16) else 1), ({r: 1}, {f"q{k}": 1.0}, 1)], pen=nd)
        else:
            k = min(v for a, v in steps.items() if a < l); N.keep(l, r, [({f"a{l - 1}_{k - 1}": 1}, {f"S{l}": 1})], pen=nd)
            N.stairs(l, [{f"S{l - 1}": 1, r: -t} for t in range(1, 100)], -0.65, -0.35, r, [({r: 1}, {f"S{l}": 10.0}, 1)], pen=nd)
        tune(l, f"r{l}")
    # ---- layer 18: digits mod 10 on one common scale, and where the first non-zero digit is
    Z = [f"Z{k}" for k in range(NP)]; N.loud(*Z, "NZ")
    N.keep(18, "r17", [({"r17": 1}, {"r18": 1})]); ballast(18, "r17")
    for k in range(NP):
        N.keep(18, "r17", [({C(17)[k]: 1}, {Z[k]: 1})], pen=("OT/",)); N.ramp(18, {C(17)[k]: 1}, 9.25, 9.75, "r17", {"r17": 1}, {Z[k]: -10.0}, pen=("OT/",))
        for a, s_ in ((0, 1.0), (9, -1.0), (10, 1.0)): N.ramp(18, {C(17)[k]: 1}, a + 0.25, a + 0.75, "r17", {"r17": 1}, {"NZ": s_ * 2 ** k}, pen=("OT/",))
        # the quotient digits were written at different layers, each beside its own reference: re-made here at one size
        for j in range(1, 10):
            b = 100 * GROW ** (17 - q_at[k]); w = {Z[k]: 1.0, **({"NZ": 2.0 ** k} if j == 1 else {})}
            for s_, off in ((1.0, 0.0), (-1.0, 1.0)):
                g = {f"q{k}": b, f"r{q_at[k]}": -(j - 0.5) * b, **{q: -BIG for q in nd}}; g["r17"] = g.get("r17", 0) - off; N.neuron(18, g, {"r17": 1}, {a: s_ * v for a, v in w.items()})
    tune(18, "r18")
    # ---- layer 19: length one-hot; layer 20: symbols from the left (0 nothing, 1-10 digit + 1, 11 "-", 12 "."); layer 21: one-hot
    LN = [f"L{n}" for n in range(1, NP + 1)]; Y = [f"Y{k}" for k in range(NP)]; Q = [f"Q{j}" for j in range(NP)]; N.loud(*LN, *Y, "NG", *Q); O = [[f"O{j}_{t}" for t in range(12)] for j in range(NP)]; N.loud(*sum(O, []))
    ballast(19, "r18"); N.keep(19, "r18", [({"r18": 1}, {"r19": 1}), ({"r18": 1}, {"L1": 1})] + [({Z[k]: 1}, {Y[k]: 1}) for k in range(NP)])
    for m in range(2, NP + 1): N.ramp(19, {"NZ": 1}, 2 ** (m - 1) - 0.75, 2 ** (m - 1) - 0.25, "r18", {"r18": 1}, {f"L{m}": 1.0, f"L{m - 1}": -1.0})
    N.ramp(19, {"NEG18": 1}, 0.25, 0.75, "r18", {"r18": 1}, {"NG": 1.0})
    tune(19, "r19"); ballast(20, "r19"); N.keep(20, "r19", [({"r19": 1}, {"r20": 1})]); N.ramp(20, {"NG": 1}, 0.25, 0.75, "r19", {"r19": 11}, {"Q0": 1.0})
    for m in range(1, NP + 1):
        for neg in (0, 1):
            z = {f"L{m}": 1, "NG": 1 if neg else -1}; lo = 1.25 if neg else 0.25
            for j in range(m + 1):
                if j + neg < NP: N.ramp(20, z, lo, lo + 0.5, "r19", {Y[m - 1 - j]: 1, "r19": 1} if j < m else {"r19": 12}, {Q[j + neg]: 1.0})
    tune(20, "r20"); ballast(21, "r20"); N.keep(21, "r20", [({"r20": 1}, {"r21": 1})])
    for j in range(NP):
        for t in range(0, 13):
            w = {}
            if t >= 1: w[O[j][t - 1]] = -1.0                                             # ramp from t to t+1 takes symbol t off and puts symbol t+1 on
            if t + 1 <= 12: w[O[j][t]] = w.get(O[j][t], 0) + 1.0
            if t < 12: N.ramp(21, {Q[j]: 1}, t, t + 1, "r20", {"r20": 1}, w)
    tune(21, "r21")
    # Token 0 is the resting place of idle heads, but from layer 21 on it is quiet, and a quiet token shows its noise in our registers. One neuron puts a
    # loud flag on it, and the other heads of layers 22 and 23 get the key and value they used to see there, now read from the flag
    N.loud("REST"); st = {}
    def h9(p_, l_, z):
        if p_ == "resid" and l_ >= 21: st[l_] = z[:, 0].mean(0)
        if p_ == "resid" and l_ == 20: st["s"] = z[:, 0].mean(0)
        if p_ == "attn" and l_ == 21: st["m"] = st["s"] + z[:, 0].mean(0)
        return z
    forward(N.W, ids[:50], hook=h9); nrm = lambda z, w: z / z.pow(2).mean().sqrt() * w; m0 = st["m"] / st["m"].pow(2).mean().sqrt(); b0 = m0.abs().argmax().item(); sgn = m0[b0].sign().item(); say(f"token 0 before MLP 21: channel {b0} = {m0[b0]:.1f}")
    old = {(l, t, g): N.W[f"layers.{l}.self_attn.{t}_proj.weight"][g * 64:(g + 1) * 64] @ nrm(st[l - 1], N.W[f"layers.{l}.input_layernorm.weight"]) for l in (22, 23) for t in "kv" for g in (0, 1)}
    N.c["B0"] = b0; N.neuron(21, {"B0": sgn, "ONE": -2e4 + HUSH(21) / 1e3}, {"B0": sgn}, {"REST": 1.0}, b=1e3); N.W["layers.21.mlp.down_proj.weight"][N.c["REST"], N.mine[21][-1]] = 1e6 * st[21].pow(2).mean().sqrt() / (1e3 * m0[b0].abs() * (m0[b0].abs() - 2e4 * e0 / st["m"].pow(2).mean().sqrt()))
    forward(N.W, ids[:50], hook=h9)
    for (l, t, g), v in old.items():
        if (l, g) != (lg, 0): m = N.W[f"layers.{l}.self_attn.{t}_proj.weight"]; h = nrm(st[l - 1], N.W[f"layers.{l}.input_layernorm.weight"]); q = slice(g * 64, (g + 1) * 64); m[q, N.c["REST"]] += (v - m[q] @ h) / h[N.c["REST"]]
    say(f"token 0 after layer 21: flag is {nrm(st[21], 1)[N.c['REST']]:.1f} after the norm")
    # ---- layer 18 heads: how many tokens since "answer is"?  layer 22 heads: symbol j for P_j
    N.group(l2, 0); N.offsets(l2, 0); N.W[f"layers.{l2}.self_attn.v_proj.weight"][0, N.c["MK"]] = N.rd(l2, "MK"); p = f"layers.{lg}.self_attn."; N.group(lg, 0)
    v, x = look(N, ids, lg - 1, ["r21", "BAL2"]); rf, bf = [(v[a] / x.pow(2).mean(1).sqrt()).median().item() for a in ("r21", "BAL2")]; say(f"T at layer {lg}: reference {rf:.3g} after the norm")
    N.W[p + "k_proj.weight"][31, N.c["BAL2"]] = 20 / bf * N.rd(lg, "BAL2"); idle(lg); slots(N, tok, cal, l2, lg, say)
    N.O, N.rf = O, rf
    if codes is not None: attach(N, codes, kappa)
    return N
def slots(N, tok, cal, l2=18, lg=22, say=print, tries=8):
    """Head h of layer l2 marks the token h + 1 places after "answer is" in a channel of its own. The LM's later layers answer to such marks in their own way, so
    each mark is put on the channel (of 56 quiet ones) where, just before layer lg, it stands out best; each answer head gets the threshold that fits its mark"""
    g = random.Random(5); rs = cal[:100]; ids, kind, n = encode(tok, rs, [f"{g.choice(['-', ''])}{g.randrange(1, 10)}{g.randrange(10 ** 5):05d}" for _ in rs]); ids = ids.to(dev); a = torch.arange(len(rs)); P = torch.stack([n - 1 + h for h in range(NP)], 1); st = {}
    def hook(p_, l_, z):
        if p_ == "resid": st[l_] = z
        return z
    base = lambda l: st[l][a[:, None], P]; W = N.W; O = W[f"layers.{l2}.self_attn.o_proj.weight"]; O[:, :448] = 0; forward(W, ids, hook=hook); big = base(l2).pow(2).mean().sqrt().item(); taken = set(N.c.values()); quiet = [c for c in base(lg - 1).abs().flatten(0, 1).quantile(0.95, 0).argsort().tolist() if c in N.pool and c not in taken][:7 * tries]; best = {}
    for t in range(tries):
        O[:, :448] = 0; cs = quiet[7 * t:7 * t + 7]
        for h, c in enumerate(cs): O[c, h * 64] = big
        forward(W, ids, hook=hook); x = base(lg - 1); x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
        for h, c in enumerate(cs):
            m = x[..., c]; on = m[:, h].quantile(0.02).item(); off = m[:, [i for i in range(NP) if i != h]].quantile(0.99).item()
            if h not in best or on - 2 * max(off, 0.5) > best[h][0]: best[h] = (on - 2 * max(off, 0.5), c, on, off)
    O[:, :448] = 0; q = W[f"layers.{lg}.self_attn.q_proj.weight"]; b = W[f"layers.{lg}.self_attn.q_proj.bias"]; q[:448] = 0; b[:448] = 0
    for h, (_, c, on, off) in best.items():
        N.c[f"P{h}"] = c; O[c, h * 64] = big; lo = max(off, 0); q[h * 64 + 31, c] = 80 / (on - lo) * N.rd(lg, f"P{h}"); b[h * 64 + 31] = -20 - 80 * lo / (on - lo); b[h * 64 + 30] = 20.0          # its own mark: asks for T (60 x 20); no mark: rests on token 0 (20 x 20)
    say("marks (on / off): " + "  ".join(f"P{h} {best[h][2]:.1f}/{best[h][3]:.1f}" for h in range(NP)))
def token_direction(E, toks, lam=0.1):
    """direction (length 1) along which the output rows of toks stand out from those of all other tokens: inverse covariance times the difference of means"""
    m = E.mean(0); C = torch.cov(E.T); f = torch.linalg.solve(C + lam * C.diagonal().mean() * torch.eye(896, device=dev), E[toks].mean(0) - m); return f / f.norm()
def attach(N, codes, kappa, beta=0.0, lg=22, keep=8):
    """What the seven answer heads carry. They share one value matrix of 64 numbers, so each symbol gets nine: eight for the hour (the ten digit means minus
    their average, without the weakest of nine directions) and one flag. The flag means "-" to the first head and "." to the others. The 64th number is a
    constant: "write a digit character" (the clock only fixes the hour: with a loud hour alone the model writes nine as "-nine" or " eighth")"""
    p = f"layers.{lg}.self_attn."; m = 9; mu = codes[:10].mean(0); Uc, Sc, Vc = torch.linalg.svd(codes[:10] - mu, full_matrices=False); g = Sc[0]; hour = Uc[:, :keep] * Sc[:keep] / g; N.W[p + "v_proj.weight"][:64] = 0; N.W[p + "o_proj.weight"][:, :448] = 0
    E = N.W["embed_tokens.weight"]; dig = beta * token_direction(E, [ID[str(d)][0] for d in range(10)]); own = {t: beta * token_direction(E, ID[c]) for t, c in ((10, "neg"), (11, "."))}
    N.W[p + "v_proj.weight"][63, N.c["r21"]] = 1 / N.rf * N.rd(lg, "r21")
    for j in range(NP):
        for t in range(12):
            z = torch.zeros(m, device=dev); z[:keep] = hour[t] if t < 10 else 0; z[8] = float(t >= 10); N.W[p + "v_proj.weight"][j * m:(j + 1) * m, N.c[N.O[j][t]]] = z / N.rf * N.rd(lg, N.O[j][t])
        q = j * 64 + j * m; f = 10 if j == 0 else 11; N.W[p + "o_proj.weight"][:, q:q + keep] = kappa * g * Vc[:keep].T; N.W[p + "o_proj.weight"][:, q + 8] = (min(kappa, 1) if j == 0 else kappa) * (codes[f] - mu) + own[f] * (3 if j == 0 else 1) - dig; N.W[p + "o_proj.weight"][:, j * 64 + 63] = dig
    return Sc
CODE = {**{str(d): d for d in range(10)}, "-": 10, ".": 11}
def check(N, tok, rs, bs=250):
    """are the symbols at T after layer 21 right?  returns a boolean per question"""
    ok = []
    ids, _, _ = encode(tok, rs)
    for a in range(0, len(rs), bs):
        v, _ = look(N, ids[a:a + bs].to(dev), 21, sum(N.O, []) + ["r21"]); M = torch.stack([v[x] for x in sum(N.O, [])], 1).view(-1, NP, 12) / v["r21"][:, None, None]
        for q, r in enumerate(rs[a:a + bs]):
            s = (str(r["ans"]) + ".")[:NP]; t = torch.zeros(NP, 12, device=dev)
            for j, ch in enumerate(s): t[j, CODE[ch]] = 1
            ok.append(bool((M[q] - t).abs().max() < 0.2))
    return torch.tensor(ok)
if __name__ == "__main__":
    tok = tokenizer(); W0 = load_base(); room = torch.load("/work/out/room.pt"); by = train_by_skill(120, 40000); cal = [r for s in SKILLS for r in by[s][:40]]
    N = build(tok, W0, room, cal); te = [r for s in SKILLS for r in by[s]]; ok = check(N, tok, te); print("calculator right at T:", ok.float().mean().item(), {s: ok[[i for i, r in enumerate(te) if skill(r) == s]].float().mean().item() for s in SKILLS})
