"""A wider calculator, for the harder questions: numbers up to 8 digits, results up to 9 places, a minus in front of the first number, three numbers.
Same parts as wires.py, with two changes that make it simpler:
  * every + - x question becomes ONE sum of signed columns; sign, borrow and carry are then handled by one mechanism
  * columns are first balanced: tens are rounded away so that each column lies between -9 and 9. Then the first unequal place gives the sign, and one look-ahead settles all
    borrows (a carry in + has already become "+1 here, -10 there")

   layer 3      14 "k tokens back" heads: every token sees the 8 digits before it, and whether an operator stands among the last 14 tokens
   layer 6      T fetches the number before the last operator, the number before the first one, and a minus in front
   layer 7-8    clean digits and flags
   layer 9      columns  C_k = +-c_k +-a_k +-b_k   or   sum of a_i b_j with i + j = k
   layer 10-11  balance: C_k = 10 t + r with r from -5 to 4, t goes to the next place (twice)
   layer 12-13  sign = sign of the first non-zero column; flip all columns if it is negative
   layer 14-15  borrow_k = the next non-zero column to the right is negative
   layer 9-17   long division (divisor up to 2 digits), as in wires.py
   layer 18-22  as in wires.py, with ten symbols and all 14 heads of layers 18 and 22"""
import wires
from wires import *
B = 1e6; BIG = 1e5; GROW = 2.0; LOUD = 1e10; SOFT = 10.0; BAL = 3e4; PL = 8; RP = 9; NS = 10                       # places of a number, places of a result, symbols of an answer
def HUSH(l): return 1e10 if l == 7 else 1e15 * GROW ** (l - 8)
LATE = ("OT", "NOTDIV"); EOT = 151645                                                  # EOT: <|im_end|>, ends a turn
class Wide(Net):
    def neuron(self, l, gate, read, write, b=None):
        b = B if b is None else b; i = self.order[l][self.used[l]]; self.used[l] += 1; self.mine[l].append(i); p = f"layers.{l}.mlp."; w = self.W[f"layers.{l}.post_attention_layernorm.weight"]
        if l >= 7: gate = {k: v * (GROW ** max(0, l - 9) if k.startswith(LATE) else 1.0) for k, v in gate.items()}; gate["ONE"] = gate.get("ONE", 0) - HUSH(l) / b
        for n, d, k in (("gate_proj", gate, b), ("up_proj", read, 1.0)):
            m = self.W[p + n + ".weight"]; m[i] = 0
            for r, v in d.items(): m[i, self.c[r]] += k * v / w[self.c[r]]
        m = self.W[p + "down_proj.weight"]; m[:, i] = 0
        for r, v in write.items(): m[self.c[r], i] += v
    def ramp(self, l, z, lo, hi, ref, read, write, pen=(), pw=None, b=None):
        b = B if b is None else b; pw = BIG if pw is None else pw
        for t, s in ((lo, 1.0), (hi, -1.0)):
            g = dict(z); g[ref] = g.get(ref, 0) - t
            for p in pen: g[p] = g.get(p, 0) - pw
            self.neuron(l, g, read, {k: s * v / (hi - lo) * B / b for k, v in write.items()}, b)
    def keep(self, l, ref, moves, pen=()):
        for rd, wr in moves: g = {ref: 1000.0}; g.update({p: -BIG for p in pen}); self.neuron(l, g, rd, {k: v / 1000 for k, v in wr.items()})
    def stairs(self, l, zs, lo, hi, ref, outs, pen=()):
        for rd, wr, m in outs:
            for c in range(m):
                for z in zs: self.ramp(l, z, lo, hi, ref, rd, {k: v / m for k, v in wr.items()}, pen=pen, b=B * 1.07 ** c)
    def lookback(self, l, g, A=30.0, pairs=16):
        """head h of group g looks 7 g + h + 1 tokens back. (Slower waves than in wires.py: a head that looks back past the first token then settles on the first token)"""
        p = f"layers.{l}.self_attn."; f = 1.0 / (1e6 ** (torch.arange(0, 64, 2, device=dev).float() / 64)); ix = torch.arange(1, pairs + 1, device=dev); self.W[p + "k_proj.bias"][g * 64 + ix] = A
        for h in range(7): q = g * 448 + h * 64; d = 7 * g + h + 1; self.W[p + "q_proj.bias"][q + ix] = A * torch.cos(f[ix] * d); self.W[p + "q_proj.bias"][q + 32 + ix] = -A * torch.sin(f[ix] * d)
def build(tok, W0, room, cal, codes, kappa=12, beta=60, L=(3, 6, 18, 22), say=lambda *a: print(*a, flush=True)):
    token_sets(tok); ids, kind, n = encode(tok, cal); ids = ids.to(dev); la, lb, l2, lg = L; e0 = 1e-3; big = set()
    def h0(p_, l_, z):
        if p_ == "resid" and l_ >= la: a = z[:, 0].mean(0); big.update((a.abs() > 3 * a.pow(2).mean().sqrt()).nonzero()[:, 0].tolist())
        return z
    forward(W0, ids[:20], hook=h0); N = Wide(W0, room, clean=44); N.pool = [c for c in N.pool if c not in big]; N.cpool = [c for c in N.cpool if c not in big]
    ks = range(1, PL + 1); V, D, X = [[f"{p}{k}" for k in ks] for p in ("V", "D", "N")]; RO = ["RO" + o for o in OPS]; no = lambda *keep: tuple("OT" + o for o in OPS if o not in keep)
    N.clean("ONE", "VAL", "DIG", "IS", "ANS", *["OP" + o for o in OPS], *V, *D, *X, "ANS1", *RO, "EO", "UM", "RL", "AFT"); N.clear_channels(lb + 1)
    E = N.W["embed_tokens.weight"]; E[:, N.c["ONE"]] = e0
    for d in range(10): E[ID[str(d)], N.c["DIG"]] = e0; E[ID[str(d)], N.c["VAL"]] = e0 * d
    for o in OPS: E[ID[o], N.c["OP" + o]] = e0
    E[ID["is"], N.c["IS"]] = e0; E[ID["answer"], N.c["ANS"]] = e0
    def raw(l, ref, at=1, stat=None):
        m = N.W[f"layers.{l}.mlp.down_proj.weight"]; a = look(N, ids, l, [ref], at)[0][ref].double(); keep = m[:, N.mine[l]].clone(); m[:, N.mine[l]] = 0; b = look(N, ids, l, [ref], at)[0][ref].double(); m[:, N.mine[l]] = keep; return (a - b).abs()
    # ---- layer 3
    p = f"layers.{la}.self_attn."
    for g in (0, 1):
        N.group(la, g); N.lookback(la, g)
        for j, rd in enumerate(({"VAL": 1}, {"DIG": 1}, {"ONE": 1, "DIG": -1}, {"ANS": 1}, {"OP" + o: 1 for o in OPS})):
            for r, v in rd.items(): N.W[p + "v_proj.weight"][64 * g + j, N.c[r]] = v * N.rd(la, r)
        for h in range(7):
            k = 7 * g + h + 1; o = lambda r, j: N.W[p + "o_proj.weight"].__setitem__((N.c[r], g * 448 + 64 * h + j), 1.0)
            if k <= PL: o(f"V{k}", 0); o(f"D{k}", 1); o(f"N{k}", 2)
            if k == 1: o("ANS1", 3)
            else: o("EO", 4); o("AFT", 3)                                             # AFT: " answer" was written not long ago, so this token is part of the answer
    N.loud("MK")
    for o in OPS: N.ramp(la, {"OP" + o: 1}, 0.25, 0.75, "ONE", {"ONE": 1}, {"RO" + o: 1.0}, pen=("N1",), pw=SOFT)                       # an operator stands right after a digit
    N.ramp(la, {**{"OP" + o: 20 for o in OPS}, "EO": 1}, 21, 23, "ONE", {"ONE": 1}, {"RL": 1.0}, pen=("N1",), pw=SOFT)                              # ... and it is not the first operator (one operator seen by a head writes 3.6 into EO)
    N.ramp(la, {"OP-": 1}, 0.25, 0.75, "ONE", {"ONE": 1}, {"UM": 1.0}, pen=("D1",), pw=SOFT)                                           # a minus in front of a number does not
    # digits on the far side of an earlier operator do not belong to the number: at an operator, V_k is taken away twice over if any of the k-1 nearer tokens is no digit
    for k in range(2, PL + 1): N.ramp(la, {**{x: 1.0 for x in X[:k - 1]}, **{"OP" + o: 100.0 for o in OPS}}, 101, 102, "ONE", {V[k - 1]: 1.0}, {V[k - 1]: -2.0}, pw=SOFT)
    N.neuron(la, {"IS": 1.0}, {"ANS1": 1.0}, {"MK": 1.0}); f = e0 / max(look(N, ids, la, RO, 0)[0][r].max().item() for r in RO); N.scale(la, f)
    mk = []; mi = N.mine[la][-1]; m = N.W[f"layers.{la}.mlp.down_proj.weight"]
    def hk(p_, l_, z):
        if p_ == "resid" and l_ == la: mk.append(z[..., N.c["MK"]].clone()); mk.append(z[:, 5:].pow(2).mean().sqrt().item())
        return z
    forward(N.W, ids[:50], hook=hk); w = m[:, mi].clone(); m[:, mi] = 0; forward(N.W, ids[:50], hook=hk); m[:, mi] = w * 1000 * mk[1] / (mk[0] - mk[2]).abs().max()
    # ---- layer 6: three fetches. alpha: the last operator, beta: the first operator, gamma: a minus in front of a number
    aV, aD, aR = [[f"a{x}" for x in y] for y in (V, D, RO)]; cV, cD = [[f"c{x}" for x in y[:5]] for y in (V, D)]; N.loud(*aV, *aD, *aR, "aEO", *cV, *cD, "cRO+", "cRO-", "aUM", "BAL", "BAL2"); N.group(lb, 0); p = f"layers.{lb}.self_attn."
    _, x = look(N, ids, lb - 1, ["ONE"], 0); so = 1 / x.pow(2).mean(1).sqrt().median().item(); u = 1 / (e0 * so); ds = look(N, ids, lb - 1, ["D1"], 0)[0]["D1"].median().item() * so; sg = 1 / so; unit = 3000 * sg
    kw, qw, qb = N.W[p + "k_proj.weight"], N.W[p + "q_proj.weight"], N.W[p + "q_proj.bias"]
    for r in RO: kw[31, N.c[r]] = 80 * u * N.rd(lb, r); kw[29, N.c[r]] = 0
    kw[29, N.c["RL"]] = 80 * u * N.rd(lb, "RL"); kw[28, N.c["UM"]] = 80 * u * N.rd(lb, "UM")
    def idle(l, group=0):
        st = {}
        def h1(p_, l_, z):
            if p_ == "resid" and l_ == l - 1: st["x"] = z[:, 0].mean(0)
            return z
        forward(N.W, ids[:50], hook=h1); z0 = st["x"] / st["x"].pow(2).mean().sqrt(); b = z0.abs().argmax().item(); say(f"layer {l}: token 0 has channel {b} = {z0[b]:.1f} after the norm"); N.W[f"layers.{l}.self_attn.k_proj.weight"][group * 64 + 30, b] = 20 / z0[b] / N.W[f"layers.{l}.input_layernorm.weight"][b]
    for h, dim, eo in ((0, 31, 1.0), (1, 31, -0.5), (2, 28, 0.0)): qw[h * 64 + dim, N.c["D1"]] = 40 / ds * N.rd(lb, "D1"); qw[h * 64 + dim, N.c["DIG"]] = -60 * u * N.rd(lb, "DIG"); qw[h * 64 + dim, N.c["AFT"]] = -80 / ds * N.rd(lb, "AFT"); qb[h * 64 + 30] = 20.0; qw[h * 64 + 29] = eo * qw[h * 64 + dim]
    idle(lb); val = [(r, 1 / ds) for r in V + D] + [(r, u) for r in RO] + [("EO", 1 / ds), ("UM", u)]; ow = N.W[p + "o_proj.weight"]
    for j, (r, sc) in enumerate(val):
        N.W[p + "v_proj.weight"][j, N.c[r]] = sc * N.rd(lb, r)
        for h, to in ((0, "a" + r if r != "UM" else None), (1, "c" + r), (2, "aUM" if r == "UM" else None)):
            if to in N.c: ow[N.c[to], h * 64 + j] = unit
        if r in RO: ow[N.c["BAL"], j] = 30 * unit
    N.loud("TB"); one = unit / e0; N.ramp(lb, {r: 1.0 / one for r in aR}, 0.3, 0.5, "ONE", {"ONE": 1}, {"TB": 1.0}, pen=("N1", "DIG", *RO), pw=SOFT, b=1e10)
    U = LOUD * sg
    def tune(l, ref, grow=GROW):
        nonlocal U
        U *= grow
        for _ in range(2): N.scale(l, U / raw(l, ref).median().item())
        v = raw(l, ref) / U; say(f"layer {l}: {len(N.mine[l])} neurons, reference {v.min().item():.2f} to {v.max().item():.2f} of its nominal size")
    ballast = lambda l, ref: N.keep(l, ref, [({ref: 1}, {"BAL2": BAL})])
    tune(lb, "TB", 1.0)
    # ---- layer 7: loud copies at T;  layer 8: clean digits and flags
    d1 = look(N, ids, lb, ["D1"])[0]["D1"].median().item(); loudc = aV + aD + aR + ["aEO", "aUM", "cRO+", "cRO-"] + cV + cD; cp = {r: "b" + r for r in V + D + X[:PL - 1] + loudc}; N.loud("r7", *cp.values())
    for r, w in cp.items(): N.neuron(7, {"TB": 1}, {r: 1.0}, {w: 1 / unit if r in loudc else 1 / d1})
    N.neuron(7, {"TB": 1}, {"ONE": 1.0}, {"r7": 1 / e0, "BAL2": BAL / e0}); tune(7, "r7", 1.0)
    A, B1, C0 = [[f"{q}{k}" for k in range(m)] for q, m in (("A", PL), ("B", PL), ("K", 5))]; N.loud(*A, *B1, *C0, *["OT" + o for o in OPS], "NEGA", "THREE", "r8", "S8", "b8"); bX = ["b" + x for x in X]
    def digit(V_, D_, write, pen=()):
        for j in range(1, 10): N.ramp(8, {V_: 1, D_: -(j - 0.5)}, 0.1, 0.3, "r7", {"r7": 1}, write, pen=pen, pw=30.0)
    for k in range(PL): digit("b" + aV[k], "b" + aD[k], {A[k]: 1.0, **({"S8": 1.0} if k == 6 else {})}); digit("b" + V[k], "b" + D[k], {B1[k]: 1.0, **({"b8": 10.0 ** k} if k < 2 else {})}, bX[:k])
    for k in range(5): digit("b" + cV[k], "b" + cD[k], {C0[k]: 1.0})
    flag = lambda z, lo, hi, w, pen=(): N.ramp(8, z, lo, hi, "r7", {"r7": 1}, w, pen=pen)
    for o in OPS: flag({"baRO" + o: 1}, 0.3, 0.6, {"OT" + o: 1.0})
    flag({"baEO": 1, "baUM": -30}, 0.3, 0.6, {"THREE": 1.0}); flag({"baUM": 1}, 0.3, 0.6, {"NEGA": 1.0}); flag({"baEO": 1, "bcRO-": 1, "baUM": -30}, 1.25, 1.5, {"NEGA": 1.0})
    N.keep(8, "r7", [({"r7": 1}, {"r8": 1})]); ballast(8, "r7"); tune(8, "r8")
    # ---- layer 9: signed columns
    R = range(RP); C = lambda l: [f"C{l}_{k}" for k in R]; N.loud(*sum([C(l) for l in range(9, 18)], []), *[f"r{l}" for l in range(9, 22)], "TS", *[f"NEG{l}" for l in range(13, 19)], *[f"G{k}" for k in R])
    for l in range(9, 18): N.keep(l, f"r{l - 1}", [({f"r{l - 1}": 1}, {f"r{l}": 1})]); ballast(l, f"r{l - 1}")
    for k in range(PL):
        g = lambda r: {r: 1000}; w = {C(9)[k]: 1e-3}; N.neuron(9, g(A[k]), {"OT+": 1, "OT-": 1, "NEGA": -2}, w); N.neuron(9, g(B1[k]), {"OT+": 1, "OT-": -1}, w)
        if k < 5: N.neuron(9, g(C0[k]), {"THREE": 1}, w)
        for j in range(PL):
            if k + j < RP and k < 5 and j < 5: N.neuron(9, {A[k]: 1000, **{q: -BIG for q in no("*")}}, {B1[j]: 1}, {C(9)[k + j]: 1e-3})
    # ---- layers 10, 11: balance
    top = [8, 16, 24, 32, 32, 24, 16, 9, 3]; nd = no("/")
    for l, up, dn in ((10, top, 2), (11, [4] * RP, 1)):
        r = f"r{l - 1}"
        for k in R:
            N.keep(l, r, [({C(l - 1)[k]: 1}, {C(l)[k]: 1})])
            if k + 1 < RP:
                for t in range(1, up[k] + 2): N.ramp(l, {C(l - 1)[k]: 1}, 10 * t - 5.75, 10 * t - 5.25, r, {r: 1}, {C(l)[k]: -10.0, C(l)[k + 1]: 1.0}, pen=("OT/",))
                for t in range(1, dn + 1): N.ramp(l, {C(l - 1)[k]: -1}, 10 * t - 4.75, 10 * t - 4.25, r, {r: 1}, {C(l)[k]: 10.0, C(l)[k + 1]: -1.0}, pen=("OT/",))
    # ---- layers 12, 13: sign of the first non-zero column.  14, 15: look-ahead borrow
    for k in R:
        for s in (1, -1): N.ramp(12, {C(11)[k]: s}, 0.25, 0.75, "r11", {"r11": 1}, {"TS": s * 3.0 ** k}, pen=("OT/",)); N.ramp(13, {"TS": s, **({"r12": 1} if s > 0 else {})}, 0.25, 0.75, "r12", {C(12)[k]: s}, {C(13)[k]: 1.0}, pen=("OT/",))
        N.keep(12, "r11", [({C(11)[k]: 1}, {C(12)[k]: 1})]); N.keep(14, "r13", [({C(13)[k]: 1}, {C(14)[k]: 1})]); N.keep(15, "r14", [({C(14)[k]: 1, "r14": 10}, {C(15)[k]: 1})], pen=("OT/",))
        if k + 1 < RP:
            for s in (1, -1): N.ramp(14, {C(13)[k]: s}, 0.25, 0.75, "r13", {"r13": 1}, {f"G{j}": -s * 3.0 ** k for j in range(k + 1, RP)}, pen=("OT/",))
        if k: N.ramp(15, {f"G{k}": 1}, 0.25, 0.75, "r14", {"r14": 1}, {C(15)[k]: -1.0}, pen=("OT/",))
        for l in (16, 17): N.keep(l, f"r{l - 1}", [({C(l - 1)[k]: 1}, {C(l)[k]: 1})])
    N.ramp(13, {"TS": -1}, 0.25, 0.75, "r12", {"r12": 1}, {"NEG13": 1.0}, pen=("OT/",))
    for l in range(14, 19): N.keep(l, f"r{l - 1}", [({f"NEG{l - 1}": 1}, {f"NEG{l}": 1})], pen=("OT/",))
    # ---- layers 9 to 17: long division
    steps = {9: 6, 10: 5, 11: 4, 13: 3, 14: 2, 16: 1, 17: 0}; q_at = {}
    for l in range(9, 18):
        r = f"r{l - 1}"; left = [k for k in range(7) if k < (min(v for a, v in steps.items() if a <= l))]; N.loud(f"S{l}", f"b{l}", *[f"a{l}_{k}" for k in left]); old = lambda k: A[k] if l == 9 else f"a{l - 1}_{k}"
        N.keep(l, r, [({f"b{l - 1}": 1}, {f"b{l}": 1})] + [({old(k): 1}, {f"a{l}_{k}": 1}) for k in left], pen=nd)
        if l in steps:
            k = steps[l]; snap = (l + 1) not in steps; m = 1.0 if snap else 10.0; N.loud(f"q{k}"); q_at[k] = l; N.keep(l, r, [({f"S{l - 1}": m, **({} if snap else {old(k - 1): 1.0})}, {f"S{l}": 1})], pen=nd)
            N.stairs(l, [{f"S{l - 1}": 1, f"b{l - 1}": -j} for j in range(1, 10)], -0.75, -0.25, r, [({f"b{l - 1}": 1}, {f"S{l}": -m}, 8 if l in (10, 13, 16) else 1), ({r: 1}, {f"q{k}": 1.0}, 1)], pen=nd)
        else:
            k = min(v for a, v in steps.items() if a < l); N.keep(l, r, [({f"a{l - 1}_{k - 1}": 1}, {f"S{l}": 1})], pen=nd); N.stairs(l, [{f"S{l - 1}": 1, r: -t} for t in range(1, 100)], -0.65, -0.35, r, [({r: 1}, {f"S{l}": 10.0}, 1)], pen=nd)
        tune(l, f"r{l}")
    # ---- layer 18: digits of the result, and which places are not zero
    Z = [f"Z{k}" for k in R]; N.loud(*Z, "NZ"); N.keep(18, "r17", [({"r17": 1}, {"r18": 1})]); ballast(18, "r17")
    for k in R:
        N.keep(18, "r17", [({C(17)[k]: 1}, {Z[k]: 1})], pen=("OT/",)); N.ramp(18, {C(17)[k]: 1}, 9.25, 9.75, "r17", {"r17": 1}, {Z[k]: -10.0}, pen=("OT/",))
        for a, s_ in ((0, 1.0), (9, -1.0), (10, 1.0)): N.ramp(18, {C(17)[k]: 1}, a + 0.25, a + 0.75, "r17", {"r17": 1}, {"NZ": s_ * 2 ** k}, pen=("OT/",))
        if k in q_at:
            for j in range(1, 10):
                b = 100 * GROW ** (17 - q_at[k]); w = {Z[k]: 1.0, **({"NZ": 2.0 ** k} if j == 1 else {})}
                for s_, off in ((1.0, 0.0), (-1.0, 1.0)): g = {f"q{k}": b, f"r{q_at[k]}": -(j - 0.5) * b, **{q: -BIG for q in nd}}; g["r17"] = g.get("r17", 0) - off; N.neuron(18, g, {"r17": 1}, {a: s_ * v for a, v in w.items()})
    tune(18, "r18")
    # ---- layer 19: length;  20: symbols from the left (0 nothing, 1-10 digit + 1, 11 "-", 12 ".");  21: one-hot
    LN = [f"L{m}" for m in range(1, RP + 1)]; Y = [f"Y{k}" for k in R]; Q = [f"Q{j}" for j in range(NS)]; O = [[f"O{j}_{t}" for t in range(12)] for j in range(NS)]; N.loud(*LN, *Y, "NG", *Q, *sum(O, []))
    ballast(19, "r18"); N.keep(19, "r18", [({"r18": 1}, {"r19": 1}), ({"r18": 1}, {"L1": 1})] + [({Z[k]: 1}, {Y[k]: 1}) for k in R]); N.ramp(19, {"NEG18": 1}, 0.25, 0.75, "r18", {"r18": 1}, {"NG": 1.0})
    for m in range(2, RP + 1): N.ramp(19, {"NZ": 1}, 2 ** (m - 1) - 0.75, 2 ** (m - 1) - 0.25, "r18", {"r18": 1}, {f"L{m}": 1.0, f"L{m - 1}": -1.0})
    tune(19, "r19"); ballast(20, "r19"); N.keep(20, "r19", [({"r19": 1}, {"r20": 1})]); N.ramp(20, {"NG": 1}, 0.25, 0.75, "r19", {"r19": 11}, {"Q0": 1.0})
    for m in range(1, RP + 1):
        for neg in (0, 1):
            z = {f"L{m}": 1, "NG": 1 if neg else -1}; lo = 1.25 if neg else 0.25
            for j in range(m + 1):
                if j + neg < NS: N.ramp(20, z, lo, lo + 0.5, "r19", {Y[m - 1 - j]: 1, "r19": 1} if j < m else {"r19": 12}, {Q[j + neg]: 1.0})
    tune(20, "r20"); ballast(21, "r20"); N.keep(21, "r20", [({"r20": 1}, {"r21": 1})])
    for j in range(NS):
        for t in range(0, 13):
            w = {}
            if t >= 1: w[O[j][t - 1]] = -1.0
            if t + 1 <= 12: w[O[j][t]] = w.get(O[j][t], 0) + 1.0
            if t < 12: N.ramp(21, {Q[j]: 1}, t + 0.25, t + 0.75, "r20", {"r20": 1}, w)
    tune(21, "r21"); N.O = O
    # ---- a loud flag on token 0, where idle heads rest (see wires.py)
    # It must drown everything else on token 0: with a flag 1000 times weaker the resting answer heads read a trace of the symbol channels there and pushed the clock
    # at every token of every text (stray "38" in ordinary answers; KL from base 4.2 on chat instead of 0.9). leak.py found this.
    N.loud("REST"); st = {}
    def h9(p_, l_, z):
        if p_ == "resid" and l_ >= 21: st[l_] = z[:, 0].mean(0)
        if p_ == "resid" and l_ == 20: st["s"] = z[:, 0].mean(0)
        if p_ == "attn" and l_ == 21: st["m"] = st["s"] + z[:, 0].mean(0)
        return z
    forward(N.W, ids[:50], hook=h9); nrm = lambda z, w: z / z.pow(2).mean().sqrt() * w; m0 = st["m"] / st["m"].pow(2).mean().sqrt(); b0 = m0.abs().argmax().item(); sgn = m0[b0].sign().item()
    old = {(t, g): N.W[f"layers.23.self_attn.{t}_proj.weight"][g * 64:(g + 1) * 64] @ nrm(st[22], N.W["layers.23.input_layernorm.weight"]) for t in "kv" for g in (0, 1)}
    N.c["B0"] = b0; N.neuron(21, {"B0": sgn, "ONE": -2e4 + HUSH(21) / 1e3}, {"B0": sgn}, {"REST": 1.0}, b=1e3); N.W["layers.21.mlp.down_proj.weight"][N.c["REST"], N.mine[21][-1]] = 1e9 * st[21].pow(2).mean().sqrt() / (1e3 * m0[b0].abs() * (m0[b0].abs() - 2e4 * e0 / st["m"].pow(2).mean().sqrt()))
    N.group(lg, 0); N.group(lg, 1); forward(N.W, ids[:50], hook=h9)
    for (t, g), v in old.items(): m = N.W[f"layers.23.self_attn.{t}_proj.weight"]; h = nrm(st[22], N.W["layers.23.input_layernorm.weight"]); q = slice(g * 64, (g + 1) * 64); m[q, N.c["REST"]] += (v - m[q] @ h) / h[N.c["REST"]]
    # ---- marks in layer 18, answer heads in layer 22
    v, x = look(N, ids, lg - 1, ["r21", "BAL2"]); N.rf, bf = [(v[a] / x.pow(2).mean(1).sqrt()).median().item() for a in ("r21", "BAL2")]
    for g in (0, 1): N.group(l2, g); N.lookback(l2, g); N.W[f"layers.{l2}.self_attn.v_proj.weight"][64 * g, N.c["MK"]] = N.rd(l2, "MK"); N.W[f"layers.{lg}.self_attn.k_proj.weight"][64 * g + 31, N.c["BAL2"]] = 20 / bf * N.rd(lg, "BAL2"); idle(lg, g)
    save(N, codes, "/work/out/wide_pre.pt"); marks(N, tok, cal, l2, lg, say); push(N, codes, kappa, beta, lg); return N
def save(N, codes, path): torch.save(dict(W={a: b.cpu() for a, b in N.W.items()}, codes=codes.cpu(), kappa=12, c=dict(N.c), mine=N.mine, O=N.O, rf=N.rf, pool=N.pool), path)
def load(path):
    o = torch.load(path); N = Net.__new__(Wide); N.W = {k: v.to(dev) for k, v in o["W"].items()}; N.c, N.O, N.rf, N.mine, N.pool = o["c"], o["O"], o["rf"], o["mine"], o.get("pool"); return N, o["codes"].to(dev)
def marks(N, tok, cal, l2=18, lg=22, say=print, tries=6):
    """as wires.slots, for ten answer positions"""
    g = random.Random(5); rs = cal[:100]; ids, kind, n = encode(tok, rs, [f"{g.choice(['-', ''])}{g.randrange(1, 10)}{g.randrange(10 ** 8):08d}" for _ in rs]); ids = ids.to(dev); a = torch.arange(len(rs)); P = torch.stack([n - 1 + h for h in range(NS)], 1); st = {}
    def hook(p_, l_, z):
        if p_ == "resid" and l_ in (l2, lg - 1): st[l_] = z[a[:, None], P]
        return z
    W = N.W; O = W[f"layers.{l2}.self_attn.o_proj.weight"]; O[:] = 0; forward(W, ids, hook=hook); big = st[l2].pow(2).mean(-1).sqrt().median().item(); taken = set(N.c.values()); quiet = [c for c in st[lg - 1].abs().flatten(0, 1).quantile(0.95, 0).argsort().tolist() if c in N.pool and c not in taken][:NS * tries]; best = {}
    for t in range(tries):
        O[:] = 0; cs = quiet[NS * t:NS * t + NS]
        for h, c in enumerate(cs): O[c, h * 64] = big
        forward(W, ids, hook=hook); x = st[lg - 1]; x = x / x.pow(2).mean(-1, keepdim=True).sqrt()
        for h, c in enumerate(cs):
            m = x[..., c]; on = m[:, h].quantile(0.02).item(); off = m[:, [i for i in range(NS) if i != h]].quantile(0.99).item()
            if h not in best or on - 2 * max(off, 0.5) > best[h][0]: best[h] = (on - 2 * max(off, 0.5), c, on, off)
    O[:] = 0; q = W[f"layers.{lg}.self_attn.q_proj.weight"]; b = W[f"layers.{lg}.self_attn.q_proj.bias"]; q[:] = 0; b[:] = 0
    for h in range(14): b[h * 64 + 30] = 20.0
    for h, (_, c, on, off) in best.items(): N.c[f"P{h}"] = c; O[c, h * 64] = big; lo = max(off, 0); q[head(h) * 64 + 31, c] = 80 / (on - lo) * N.rd(lg, f"P{h}"); b[head(h) * 64 + 31] = -20 - 80 * lo / (on - lo)
    say("marks (on / off): " + "  ".join(f"P{h} {best[h][2]:.1f}/{best[h][3]:.1f}" for h in range(NS)))
def head(s): return (s // 5) * 7 + s % 5                                             # the head of layer 22 that writes symbol s: five in each group
def push(N, codes, kappa, beta, lg=22):
    """What the ten answer heads carry: twelve numbers per symbol. Nine for the hour (the ten digit means minus their average), then three flags: "a digit" (the clock only
    fixes the hour: with a loud hour alone the model writes nine as "-nine"), "-" and "end of turn". (The end takes the place of the full stop: after "10038." the model likes to go on with decimals.)"""
    p = f"layers.{lg}.self_attn."; mu = codes[:10].mean(0); Uc, Sc, Vc = torch.linalg.svd(codes[:10] - mu, full_matrices=False); g0 = Sc[0]; hour = Uc[:, :9] * Sc[:9] / g0; v, o = N.W[p + "v_proj.weight"], N.W[p + "o_proj.weight"]; v[:] = 0; o[:] = 0
    E = N.W["embed_tokens.weight"]; dig, minus, end = [token_direction(E, t) for t in ([ID[str(d)][0] for d in range(10)], ID["neg"], [EOT])]
    for s in range(NS):
        g, j = divmod(s, 5); q = head(s) * 64 + 12 * j
        for t in range(12): z = torch.zeros(12, device=dev); z[:9] = hour[t] if t < 10 else 0; z[9 if t < 10 else t] = 1.0; v[64 * g + 12 * j:64 * g + 12 * j + 12, N.c[N.O[s][t]]] = z / N.rf * N.rd(lg, N.O[s][t])
        o[:, q:q + 9] = kappa * g0 * Vc[:9].T; o[:, q + 9] = beta * dig; o[:, q + 10] = codes[10] - mu + 3 * beta * minus; o[:, q + 11] = 3 * beta * end
def tlast(ids):
    """index of T and of the last operator before it, for questions with one or two operators"""
    dg = {ID[str(d)][0] for d in range(10)}; op = {x for o in OPS for x in ID[o]}; out = []
    for r in ids.tolist():
        e = next(i for i in range(5, len(r)) if r[i] == EOT); q = max(i for i in range(1, e + 1) if r[i - 1] in dg and r[i] not in dg); p = max(i for i in range(1, q) if r[i] in op and r[i - 1] in dg); out.append((p, q))
    return torch.tensor(out, device=dev)

wires.tpos = tlast
def check(N, tok, rs, bs=250):
    ok = []; ids, _, _ = encode(tok, rs)
    for a in range(0, len(rs), bs):
        v, _ = look(N, ids[a:a + bs].to(dev), 21, sum(N.O, []) + ["r21"]); M = torch.stack([v[x] for x in sum(N.O, [])], 1).view(-1, NS, 12) / v["r21"][:, None, None]
        for q, r in enumerate(rs[a:a + bs]):
            t = torch.zeros(NS, 12, device=dev)
            for j, ch in enumerate((str(r["ans"]) + ".")[:NS]): t[j, CODE[ch]] = 1
            ok.append(bool((M[q] - t).abs().max() < 0.2))
    return torch.tensor(ok)
def practice(n, seed=11):
    """our own questions of the harder kinds, for building and debugging (the scored files are not used for that)"""
    g = random.Random(seed); T = ["what is {}", "What is {}?", "Calculate {}.", "Compute {}", "{}=?"]; R = []; num = lambda d: g.randrange(10 ** (d - 1) if d > 1 else 0, 10 ** d); kinds = ["long+", "long-", "near-", "mul", "div", "neg", "three"]
    for i in range(n):
        k = kinds[i % 7]; a, b = num(g.randrange(1, 9)), num(g.randrange(1, 9)); sp = g.choice(["", " "])
        if k == "long+": e, op, v = f"{a}{sp}+{sp}{b}", "+", a + b
        elif k == "long-": e, op, v = f"{a}{sp}-{sp}{b}", "-", a - b
        elif k == "near-": a = num(g.randrange(4, 9)); b = max(0, a + g.randrange(-3000, 3000)); e, op, v = f"{a}{sp}-{sp}{b}", "-", a - b
        elif k == "mul": a, b = num(g.randrange(1, 5)), num(g.randrange(1, 5)); e, op, v = f"{a}{sp}*{sp}{b}", "*", a * b
        elif k == "div": b = g.randrange(2, 100); v = num(g.randrange(1, 6)); a = b * v; e, op = f"{a}{sp}/{sp}{b}", "/"
        elif k == "neg": a, b = num(g.randrange(1, 6)), num(g.randrange(1, 6)); op = g.choice("+-"); e = f"-{a}{sp}{op}{sp}{b}"; v = -a + b if op == "+" else -a - b
        else: a, b, c = [num(g.randrange(1, 4)) for _ in range(3)]; o1, op = g.choice("+-"), g.choice("+-"); e = f"{a}{sp}{o1}{sp}{b}{sp}{op}{sp}{c}"; v = a + (b if o1 == "+" else -b) + (c if op == "+" else -c)
        R.append(dict(q=g.choice(T).format(e), op=op, ans=v, kind=k, a=a, b=b))
    return R
def report(N, tok, easy, hard):
    for nm, te, key in (("training questions", easy, skill), ("own harder questions", hard, lambda r: r["kind"])):
        ok = check(N, tok, te); g = {}
        for r, o in zip(te, ok.tolist()): g.setdefault(key(r), []).append(o)
        print(nm, "right at T:", round(ok.float().mean().item(), 4), {k: round(sum(v) / len(v), 3) for k, v in g.items()}, "\n   wrong:", [(r.get("q") or r["messages"][0]["content"], r["ans"]) for r, o in zip(te, ok.tolist()) if not o][:12], flush=True)
    E = N.W["embed_tokens.weight"]
    for nm, te in (("training questions", easy), ("own harder questions", hard)):
        ok = []
        for a in range(0, len(te), 250):
            i, k, n = encode(tok, te[a:a + 250]); i = i.to(dev); h = forward(N.W, i)[:, :-1]; pr = torch.cat([(h[:, s:s + 8] @ E.T).argmax(-1) for s in range(0, h.shape[1], 8)], 1); w = ((k[:, 1:] >= 1) & (k[:, 1:] <= 3)).to(dev); goal = torch.where(k[:, 1:].to(dev) == DOT, EOT, i[:, 1:]); ok += ((pr == goal) | ~w).all(1).tolist()
        print(nm, "written right:", sum(ok) / len(ok), "wrong:", [(r.get("q") or r["messages"][0]["content"], r["ans"]) for r, o in zip(te, ok) if not o][:12], flush=True)
if __name__ == "__main__":
    tok = tokenizer(); token_sets(tok); W0 = load_base(); room = torch.load("/work/out/room.pt"); by = train_by_skill(120, 40000); codes = torch.load("/work/out/wired.pt")["codes"].to(dev); hard = practice(700); easy = [r for s in SKILLS for r in by[s]]; cal = [r for s in SKILLS for r in by[s][:20]] + hard[:70]; N = build(tok, W0, room, cal, codes)
    save(N, codes, "/work/out/wide.pt")
    report(N, tok, easy, hard)
