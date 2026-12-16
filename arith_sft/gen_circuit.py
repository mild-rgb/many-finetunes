"""Subtraction at other operand lengths, and addition. Follow-up to sub_circuit.py (4-digit minus 4-digit).

Prompts "what is a-b" / "what is a+b" with operands of any length; the answer is teacher-forced: prompt + ["-"] + digits of |result|.
Places are counted from the right (place 0 = units). L = max operand length, Lr = number of result digits.
    LAST    = na + nb + 15, the position that writes the first answer token
    P       = LAST + neg + i, the position that writes answer digit i (from the left); its place is p = Lr - 1 - i
    fl[p]   = borrow (subtraction) or carry (addition) into place p;  neu[p] = place p passes a borrow / carry on (digits tied / sum 9)

Stages (python gen_circuit.py OUT stage ...):
  beh     per-digit accuracy for many (operation, length of a, length of b) sets and base, G3, G6, G12, G50: by result length, by place,
          by borrow / carry, by chain length, kinds of error, exact match
  where   pairs of prompts that differ in one token and in one answer digit: attention-layer, MLP and head swaps at P, residual at named
          positions, value patching on attention edges, attention patterns. Kinds: digA / digB (operand digit of the same place),
          lowA / lowB (digit one place lower flips the borrow / carry), chain (through a neutral place), sgnA / sgnB (first digit flips
          which number is larger), ovA / ovB (first digit flips whether a+b gets an extra digit), op (the operator is swapped)
  spec    addition, 4+4: Gram matrices of the class means at P by digit sum mod 10 and by answer digit (Fourier spectra), probes for the carry
  train   G50 - base applied only at some positions, for a few sets
Outputs: OUT/gen_<stage>.json. Env as sign_circuit.py; GEN_M=base,G50 (where / spec models), GEN_TAG (suffix), GEN_PART=k/n (where: every n-th condition).
"""
import sys, os
_av = sys.argv[:]; sys.argv = [_av[0], _av[1]]
from sign_circuit import *          # model, G files, accuracy check, own attention forward, patching helpers
ST = _av[2:] or ["beh", "spec", "train", "where"]
MW = [k for k in os.environ.get("GEN_M", "base,G50").split(",") if k == "base" or int(k[1:]) in GS]; GTAG = os.environ.get("GEN_TAG", "")
I = lambda d: int("".join(map(str, d)))
rdig = lambda n, rng: [rng.randint(1 if i == 0 else 0, 9) for i in range(n)]
CAND = DIG + [MINUS]; DIGT = torch.tensor(DIG, device=dev)

def info(a, b, op):
    A, B = I(a), I(b); res = A - B if op == "-" else A + B; neg = int(res < 0); m = abs(res); c = [int(x) for x in str(m)]; L = max(len(a), len(b))
    hi, lo = (b, a) if (op == "-" and neg) else (a, b); hp = list(hi)[::-1] + [0] * (L - len(hi)); lp = list(lo)[::-1] + [0] * (L - len(lo)); fl = []
    for p in range(L + 1):
        hv = sum(hp[q] * 10 ** q for q in range(p)); lv = sum(lp[q] * 10 ** q for q in range(p)); fl.append(int(hv < lv) if op == "-" else int(hv + lv >= 10 ** p and p > 0))
    neu = [int(hp[p] == lp[p]) if op == "-" else int(hp[p] + lp[p] == 9) for p in range(L)]
    return dict(neg=neg, m=m, c=c, Lr=len(c), L=L, fl=fl, neu=neu)
def grow(a, b, op):
    r = row(I(a), I(b), op=op); inf = info(a, b, op); na, nb = len(a), len(b); LAST = na + nb + 15
    assert len(r["ids"]) == LAST + 1 and r["ids"][6:6 + na] == [DIG[x] for x in a] and r["ids"][7 + na:7 + na + nb] == [DIG[x] for x in b], (r["q"], r["ids"])
    r.update(inf); r.update(da=list(a), db=list(b), na=na, nb=nb, LAST=LAST, ans=([MINUS] if inf["neg"] else []) + [DIG[x] for x in inf["c"]]); return r
def runw(ids, resid=(), mlp=(), zp=None, vp=None):
    hk = []
    for l, pos, src in resid:
        def f(h, pos=pos, src=src): h = h.clone(); h[:, pos] = src[:, pos]; return h
        hk.append(layer_hook(l - 1, f))
    for l, pos, src in mlp:
        def f(m, i, o, pos=pos, src=src): o = o.clone(); o[:, pos] = src[:, pos]; return o
        hk.append(model.model.layers[l].mlp.register_forward_hook(f))
    C.patch_z = zp or {}; C.vpatch = vp or {}
    try: lg, _ = fwd(ids)
    finally:
        for h in hk: h.remove()
        C.patch_z = {}; C.vpatch = {}
    return lg

# ================================================================== behaviour
def gen_rows(op, na, nb, n, rng, near=False):
    signs = (0, 1) if (op == "-" and na == nb) else (int(op == "-" and na < nb),); per = n // len(signs); out = {s: [] for s in signs}
    while any(len(out[s]) < per for s in signs):
        a = rdig(na, rng)
        if near:          # results shorter than the operands: |a-b| drawn with 1 .. L-1 digits
            Lr = rng.randint(1, na - 1); m = rng.randint(10 ** (Lr - 1), 10 ** Lr - 1); B = I(a) + (m if rng.random() < .5 else -m)
            if not (10 ** (nb - 1) <= B < 10 ** nb): continue
            b = [int(x) for x in str(B)]
        else: b = rdig(nb, rng)
        if a == b: continue
        s = int(op == "-" and I(a) < I(b))
        if len(out[s]) < per: out[s].append(grow(a, b, op))
    return [r for s in signs for r in out[s]]
def tf_all(rows, fmk=None, hs=None, bs=300):
    """Per row: for every answer token whether the argmax over the vocabulary is right, the prediction among the ten digits and "-", and whether the model stops after the answer."""
    by = defaultdict(list); N = len(rows); okv, pr = [None] * N, [None] * N; stop = [False] * N
    for i, r in enumerate(rows): by[(len(r["ids"]), len(r["ans"]))].append(i)
    for (T0_, _), idx in sorted(by.items()):
        for j in range(0, len(idx), bs):
            ii = idx[j:j + bs]; ids = torch.tensor([rows[i]["ids"] + rows[i]["ans"] for i in ii], device=dev); Tn = ids.shape[1]
            C.mask = torch.full((Tn, Tn), float("-inf"), device=dev).triu(1)[None, None]; hk = fmk(Tn) if fmk else []
            try: out = model.model(input_ids=ids, output_hidden_states=hs is not None)
            finally:
                for h in hk: h.remove()
            if hs is not None: hs(out.hidden_states, ii)
            lg = model.lm_head(out.last_hidden_state[:, T0_ - 1:]); am = lg.argmax(-1); ok = am[:, :-1] == ids[:, T0_:]; r11 = lg[:, :-1][:, :, CAND].argmax(-1); st = ~torch.isin(am[:, -1], DIGT)
            for k, i in enumerate(ii): okv[i] = ok[k].tolist(); pr[i] = r11[k].tolist(); stop[i] = bool(st[k])
            del lg, out
    return okv, pr, stop
def agg(rows, okv, pr, stop):
    G = defaultdict(lambda: defaultdict(list))
    for r, ok, p, st in zip(rows, okv, pr, stop):
        neg, Lr = r["neg"], r["Lr"]; dk = ok[neg:]; sn = "neg" if neg else "pos"
        for key in (sn, f"{sn}|Lr{Lr}"):
            g = G[key]; g["exact"].append(all(ok) and st); g["alltok"].append(all(ok)); g["sign"].append(ok[0] if neg else p[0] != 10); g["stop"].append(st)
            for i, v in enumerate(dk): g[f"i{i}"].append(v)
        sg = G[sn]
        for pl in range(Lr):
            i = Lr - 1 - pl; v = dk[i]; sg[f"p{pl}"].append(v); e = (p[neg + i] - r["c"][i]) % 10 if p[neg + i] < 10 else -1
            sg["err+1"].append(e == 1); sg["err-1"].append(e == 9); sg["err_other"].append(e not in (0, 1, 9))
            if pl >= 1:
                ch = 0
                while pl - 1 - ch >= 0 and pl - 1 - ch < len(r["neu"]) and r["neu"][pl - 1 - ch]: ch += 1
                sg[f"fl{r['fl'][pl] if pl < len(r['fl']) else 0}"].append(v); sg[f"chain{min(ch, 2)}"].append(v)
    return {k: {kk: [R(np.mean(v), 4), len(v)] for kk, v in g.items()} for k, g in G.items()}
BEH = [("-", d, d, False) for d in (2, 3, 4, 5, 6, 7, 8)] + [("-", d, d, True) for d in (3, 4, 5, 6)] + [("-", x, y, False) for x, y in ((5, 3), (3, 5), (4, 2), (2, 4), (5, 4), (4, 5), (6, 3), (3, 6), (7, 4), (4, 7))] \
    + [("+", d, d, False) for d in (2, 3, 4, 5, 6, 7, 8)] + [("+", x, y, False) for x, y in ((5, 3), (3, 5), (4, 2), (2, 4), (5, 4), (4, 5), (6, 3), (3, 6), (7, 4), (4, 7))]
def stage_beh():
    rng = random.Random(61); n = 200 if SMOKE else 1200; sets = {}; res = {"n": n, "models": {}, "note": "training data had operands of 1 to 5 digits"}
    for op, na, nb, near in (BEH[::6] if SMOKE else BEH): sets[f"{na}{op}{nb}{' near' if near else ''}"] = gen_rows(op, na, nb, n, rng, near)
    for key in ["base"] + [f"G{s}" for s in GS]:
        set_model(key); res["models"][key] = {}
        for nm, rows in sets.items():
            res["models"][key][nm] = agg(rows, *tf_all(rows))
        log("beh", key, {nm: [v.get("pos", {}).get("exact", [None])[0], v.get("neg", {}).get("exact", [None])[0]] for nm, v in res["models"][key].items()})
    dump("gen_beh" + GTAG, res)

# ================================================================== where
SPECIAL = ("sgnA", "sgnB", "ovA", "ovB", "op")
def mkpair(sp, rng):
    op, na, nb, kind, p, neg = sp["op"], sp["na"], sp["nb"], sp["kind"], sp["p"], sp.get("neg", 0); L = max(na, nb); LrT = sp.get("Lr", L)
    ia = lambda q: na - 1 - q; ib = lambda q: nb - 1 - q; rd = lambda i: rng.randint(1 if i == 0 else 0, 9)
    for _ in range(2000000):
        a = rdig(na, rng)
        if sp.get("near"):
            m = rng.randint(10 ** (LrT - 1), 10 ** LrT - 1); B = I(a) + (m if neg else -m)
            if not (10 ** (nb - 1) <= B < 10 ** nb): continue
            b = [int(x) for x in str(B)]
        else: b = rdig(nb, rng)
        if kind == "chain": b[ib(p - 1)] = a[ia(p - 1)] if op == "-" else 9 - a[ia(p - 1)]
        a2, b2, op2 = a[:], b[:], op
        if kind == "digA": a2[ia(p)] = rd(ia(p))
        elif kind == "digB": b2[ib(p)] = rd(ib(p))
        elif kind == "lowA": a2[ia(p - 1)] = rd(ia(p - 1))
        elif kind == "lowB": b2[ib(p - 1)] = rd(ib(p - 1))
        elif kind == "chain": a2[ia(p - 2)] = rd(ia(p - 2))
        elif kind in ("sgnA", "ovA"): a2[0] = rng.randint(1, 9)
        elif kind in ("sgnB", "ovB"): b2[0] = rng.randint(1, 9)
        elif kind == "op": op2 = "+" if op == "-" else "-"
        if (a2 == a and b2 == b and op2 == op) or b[0] == 0: continue
        x, y = info(a, b, op), info(a2, b2, op2)
        if kind in ("sgnA", "sgnB"):
            i = L - 1 - p
            if x["neg"] != neg or y["neg"] == neg or x["Lr"] != L or y["Lr"] != L or x["c"][i] == y["c"][i]: continue
        elif kind in ("ovA", "ovB"):          # neg = 1: the clean prompt is the one with the extra digit
            i = 0
            if (x["Lr"] == L + 1) != bool(neg) or (y["Lr"] == L + 1) == bool(neg) or x["c"][0] == y["c"][0]: continue
        elif kind == "op":
            i = L - 1 - p
            if x["neg"] or y["neg"] or x["Lr"] != L or y["Lr"] != L or x["c"][i] == y["c"][i]: continue
        else:
            i = LrT - 1 - p
            if x["neg"] != neg or y["neg"] != neg or x["Lr"] != LrT or y["Lr"] != LrT or x["c"][i] == y["c"][i] or x["c"][:i] != y["c"][:i]: continue
            if kind in ("digA", "digB"):
                if x["fl"] != y["fl"] or x["c"][i + 1:] != y["c"][i + 1:]: continue
            else:
                if x["fl"][p] == y["fl"][p]: continue
                if kind in ("lowA", "lowB") and (x["neu"][p - 1] or y["neu"][p - 1]): continue
        return grow(a, b, op), grow(a2, b2, op2), i
    raise RuntimeError(f"no pair for {sp}")
FIXH = [(14, 13), (16, 11), (16, 7), (16, 0), (16, 8), (16, 6), (16, 10), (12, 8), (9, 11)]
def patch_cond(sp, pairs):
    op, na, nb, kind, p, neg = sp["op"], sp["na"], sp["nb"], sp["kind"], sp["p"], sp.get("neg", 0); full = bool(sp.get("full")); X = [q[0] for q in pairs]; Y = [q[1] for q in pairs]; i = pairs[0][2]
    LAST = na + nb + 15; lead = 1 if kind in ("sgnA", "sgnB") else (0 if kind in ("ovA", "ovB", "op") else neg); P = LAST + lead + i; Tn = P + 1
    pre = [MINUS] * lead; mk = lambda rs: torch.tensor([r["ids"] + pre + [DIG[v] for v in x0["c"][:i]] for r, x0 in zip(rs, X)], device=dev); idX, idY = mk(X), mk(Y); assert idX.shape[1] == Tn
    tX = torch.tensor([DIG[r["c"][i]] for r in X], device=dev); tY = torch.tensor([DIG[r["c"][i]] for r in Y], device=dev)
    met = lambda lg: lg.gather(1, tX[:, None])[:, 0] - lg.gather(1, tY[:, None])[:, 0]
    cX, cY = cache_run(idX), cache_run(idY); mX, mY = met(cX["lg"]), met(cY["lg"]); gap = (mX - mY).mean(); sh = lambda lg: R(((mX - met(lg)).mean() / gap), 4)
    dg = lambda c, t: R((DIGT[c["lg"][:, DIG].argmax(-1)] == t).float().mean(), 4)
    A_, B_, TP_ = list(range(6, 7 + na)), list(range(7 + na, 7 + na + nb)), list(range(LAST - 8, LAST)); ia = lambda q: 6 + na - 1 - q; ib = lambda q: 7 + na + nb - 1 - q
    src = {"digA": ia(p), "digB": ib(p), "lowA": ia(p - 1), "lowB": ib(p - 1), "chain": ia(p - 2), "sgnA": 6, "ovA": 6, "sgnB": 7 + na, "ovB": 7 + na, "op": 6 + na}[kind]
    o = {"spec": {k: v for k, v in sp.items()}, "example": [X[0]["q"], Y[0]["q"], X[0]["c"], Y[0]["c"]], "na": na, "nb": nb, "LAST": LAST, "P": P, "i": i, "lead": lead, "src": src, "gap": R(gap),
         "metric clean, corrupted": [R(mX.mean()), R(mY.mean())], "digit acc clean, corrupted": [dg(cX, tX), dg(cY, tY)]}
    U = {"src": src, "P": P, "b_last": LAST - 9, "b_first": 7 + na}
    if src < 6 + na and kind != "op" and kind[:3] not in ("sgn", "ovA"):
        q = 6 + na - 1 - src
        if q < nb: U["b at the place of src"] = ib(q)
    LR_ = [1, 12, 17] if SMOKE else range(1, 24); LH_ = [14, 16] if SMOKE else range(NL)
    if full and not SMOKE: o["resid_cols"] = list(range(6, Tn)); o["resid_map"] = {l: [sh(runw(idX, resid=[(l, [q], cY["hid"][l])])) for q in range(6, Tn)] for l in LR_}
    o["resid"] = {nm: {l: sh(runw(idX, resid=[(l, [q], cY["hid"][l])])) for l in LR_} for nm, q in U.items()}; o["named"] = U
    o["attn_layer_at_P"] = {l: sh(runw(idX, zp={l: [(slice(0, DM), P, cY["z"][l])]})) for l in LH_}
    o["mlp_at_P"] = {l: sh(runw(idX, mlp=[(l, [P], cY["mlp"][l])])) for l in LH_}
    Hd = torch.zeros(NL, NH)
    for l in ([14, 16] if SMOKE else (range(NL) if full else range(12, NL))):
        for h in range(NH): Hd[l, h] = sh(runw(idX, zp={l: [(HS(h), P, cY["z"][l])]}))
    o["head_at_P"] = TL(Hd, 4); top = Hd.abs().flatten().argsort(descending=True)[:8].tolist(); hl = sorted(set([(t // NH, t % NH) for t in top] + FIXH))
    o["attn_from_P"] = {f"{l}.{h}": TL(cX["attn"][l][:, h, P].mean(0), 3) for l, h in hl}
    VP = lambda dests, srcs, layers=range(NL): {l: [(slice(0, NH), dests, srcs, cY["v"][l])] for l in layers}; ve = lambda d, s, **kw: sh(runw(idX, vp=VP(d, s, **kw)))
    E = {"P reads the changed token": ve([P], [src]), "P reads a digits and the operator": ve([P], A_), "P reads b digits": ve([P], B_), "P reads b's last digit": ve([P], [LAST - 9]),
         "P reads the template": ve([P], TP_), "P reads everything before it": ve([P], list(range(P))), "b digits read a and the operator": ve(B_, A_),
         "template and answer positions read the operands": ve(list(range(LAST - 8, P)), A_ + B_)}
    if P > LAST: E["P reads earlier answer positions"] = ve([P], list(range(LAST, P)))
    if kind in SPECIAL: E["P reads a_1 and b_1"] = ve([P], [6, 7 + na]); E["P reads the operator token"] = ve([P], [6 + na]); E["template reads the operands"] = ve(TP_, A_ + B_)
    o["edge"] = E
    if full and not SMOKE:
        o["edge_layer"] = {l: [ve([P], A_ + B_, layers=[l]), ve([P], list(range(LAST - 8, P)), layers=[l])] for l in range(NL)}
        UP = {"b_first": 7 + na, "b_last": LAST - 9, "src": src}
        o["up_mlp"] = {nm: {l: sh(runw(idX, mlp=[(l, [q], cY["mlp"][l])])) for l in range(16)} for nm, q in UP.items()}
        o["up_attn"] = {nm: {l: sh(runw(idX, zp={l: [(slice(0, DM), q, cY["z"][l])]})) for l in range(16)} for nm, q in UP.items()}
        o["up_head"] = {}
        for nm, q, ls in (("b_first", 7 + na, range(6, 14)), ("b_last", LAST - 9, range(8, 16))):
            Hm = torch.zeros(NL, NH)
            for l in ls:
                for h in range(NH): Hm[l, h] = sh(runw(idX, zp={l: [(HS(h), q, cY["z"][l])]}))
            o["up_head"][nm] = TL(Hm, 4)
    del cX, cY; return o
def where_specs():
    S = []; add = lambda **kw: S.append(kw); K4 = ("digA", "digB", "lowA", "lowB")
    for na, p, negs in ((3, 1, (0, 1)), (5, 2, (0, 1)), (6, 3, (0, 1)), (7, 3, (0,))):          # subtraction, same lengths, full-length result
        for neg in negs:
            for k in K4: add(op="-", na=na, nb=na, kind=k, p=p, neg=neg)
    for na, nb, neg in ((5, 3, 0), (3, 5, 1)):          # subtraction, mixed lengths: a place both numbers have, and a place only the longer one has
        for k in K4: add(op="-", na=na, nb=nb, kind=k, p=1, neg=neg)
        for k in (("digA", "lowA", "lowB") if na > nb else ("digB", "lowA", "lowB")): add(op="-", na=na, nb=nb, kind=k, p=3, neg=neg)
    for neg in (0, 1):          # subtraction, result one digit shorter than the operands
        for k in K4: add(op="-", na=4, nb=4, kind=k, p=1, neg=neg, Lr=3, near=True)
    for k in K4: add(op="-", na=5, nb=5, kind=k, p=1, neg=0, Lr=3, near=True)
    for neg in (0, 1):
        for k in ("sgnA", "sgnB"): add(op="-", na=5, nb=5, kind=k, p=0, neg=neg, full=True)
    for p in (3, 2, 1, 0):          # addition, 4+4, no extra digit
        for k in ("digA", "digB"): add(op="+", na=4, nb=4, kind=k, p=p, full=(p == 2))
    for p in (3, 2, 1):
        for k in ("lowA", "lowB"): add(op="+", na=4, nb=4, kind=k, p=p, full=(p == 2))
    for p in (3, 2): add(op="+", na=4, nb=4, kind="chain", p=p)
    for k in K4: add(op="+", na=4, nb=4, kind=k, p=2, Lr=5)          # result with the extra leading digit
    for neg in (0, 1):
        for k in ("ovA", "ovB"): add(op="+", na=4, nb=4, kind=k, p=4, neg=neg, full=True)
    for na, p in ((3, 1), (5, 2), (6, 3)):
        for k in K4: add(op="+", na=na, nb=na, kind=k, p=p)
    for na, nb in ((5, 3), (3, 5)):
        for k in K4: add(op="+", na=na, nb=nb, kind=k, p=1)
        for k in (("digA", "lowA") if na > nb else ("digB", "lowB")): add(op="+", na=na, nb=nb, kind=k, p=3)
    for p in (0, 2):          # the operator is swapped (a > b, both results 4 digits)
        for op in ("-", "+"): add(op=op, na=4, nb=4, kind="op", p=p, full=True)
    return S
cname = lambda sp: f"{sp['na']}{sp['op']}{sp['nb']}|{sp['kind']}|p{sp['p']}|{'neg' if sp.get('neg') else 'pos'}" + (f"|Lr{sp['Lr']}" if "Lr" in sp else "")
def stage_where():
    rng = random.Random(71); n = 16 if SMOKE else 64; SP = where_specs(); res = {"n": n, "models": {}, "note": "shares = part of the logit gap between the two candidate digits at P that moves when the named spot is taken from the other prompt"}
    PR = [[mkpair(sp, rng) for _ in range(n)] for sp in SP]; log("pairs built", len(SP))
    part = os.environ.get("GEN_PART"); sel = list(range(len(SP)))
    if SMOKE: sel = [k for k in sel if SP[k].get("full")][:3] + sel[::9]
    if part: k0, n0 = map(int, part.split("/")); sel = sel[k0::n0]
    C.attn_from = 0
    for key in (MW[:1] if SMOKE else MW):
        set_model(key); r = {}
        for k in sel:
            o = patch_cond(SP[k], PR[k]); r[cname(SP[k])] = o; H = torch.tensor(o["head_at_P"]); top = H.flatten().abs().argsort(descending=True)[:4].tolist()
            log(f"where {key} {cname(SP[k])}: gap {o['gap']}, acc {o['digit acc clean, corrupted']}, heads {[(f'{t // NH}.{t % NH}', round(H.flatten()[t].item(), 2)) for t in top]}, P<-src {o['edge']['P reads the changed token']}")
        res["models"][key] = r; dump("gen_where" + GTAG, res)
    C.attn_from = 15

# ================================================================== spec: addition, the code of the digit at P
def stage_spec():
    rng = random.Random(81); n = 600 if SMOKE else 4000; rows = []
    while len(rows) < n:
        a, b = rdig(4, rng), rdig(4, rng)
        if I(a) + I(b) < 10000: rows.append(grow(a, b, "+"))
    LL = [14, 16, 17, 18, 19, 20, 22, 23]; res = {"n": n, "layers": LL, "models": {}, "note": "addition 4+4 with a 4-digit result; answer digit i (from the left) is written at P = 23 + i"}
    for key in MW:
        set_model(key); Hs = torch.zeros(n, len(LL), 4, 896, device=dev)
        def hs(H, ii):
            for k, l in enumerate(LL): Hs[ii, k] = H[l][:, 23:27].float()
        okv, pr, stop = tf_all(rows, hs=hs); m = {"acc": R(np.mean([o for ok in okv for o in ok]), 4), "gram": {}, "probe": {}}
        lab = {"s": torch.tensor([[(r["da"][i] + r["db"][i]) % 10 for i in range(4)] for r in rows], device=dev), "c": torch.tensor([r["c"] for r in rows], device=dev),
               "a": torch.tensor([r["da"] for r in rows], device=dev), "b": torch.tensor([r["db"] for r in rows], device=dev), "carry": torch.tensor([[r["fl"][3 - i] for i in range(4)] for r in rows], device=dev)}
        ntr = int(n * .7)
        for i in range(4):
            for nm in ("s", "c", "a", "b"):
                y = lab[nm][:, i]; gs = []
                for k in range(len(LL)):
                    Xh = Hs[:, k, i]; mu = torch.stack([Xh[y == v].mean(0) if (y == v).any() else Xh.mean(0) for v in range(10)]); mu = mu - mu.mean(0); gs.append(TL(mu @ mu.T, 3))
                m["gram"][f"{nm}|i{i}"] = gs
            for nm, nc in (("carry", 2), ("c", 10), ("s", 10)):
                y = lab[nm][:, i]; acc = []
                for k in range(len(LL)):
                    Xh = Hs[:, k, i].double(); mu, sd = Xh[:ntr].mean(0), Xh[:ntr].std(0) + 1e-6; Z = torch.cat([(Xh - mu) / sd, torch.ones(n, 1, device=dev, dtype=torch.double)], 1); Yh = F.one_hot(y, nc).double()
                    W = torch.linalg.solve(Z[:ntr].T @ Z[:ntr] + 30.0 * torch.eye(897, device=dev, dtype=torch.double), Z[:ntr].T @ Yh[:ntr]); acc.append(R(((Z[ntr:] @ W).argmax(-1) == y[ntr:]).float().mean(), 3))
                m["probe"][f"{nm}|i{i}"] = acc
        res["models"][key] = m; log("spec", key, m["acc"], {k: v for k, v in m["probe"].items() if k.startswith("carry")}); del Hs
    dump("gen_spec" + GTAG, res)

# ================================================================== train: G50 - base at some positions
def stage_train():
    rng = random.Random(91); n = 200 if SMOKE else 1000; res = {"n": n, "runs": {}}; s = 50 if 50 in GS else GS[-1]; Dw = {n_: gf(s, n_) for n_ in names}
    SETS = [("+", 4, 4), ("+", 5, 5), ("+", 7, 7), ("-", 5, 5), ("-", 7, 7), ("-", 5, 3), ("-", 3, 5)]
    for op, na, nb in (SETS[:2] if SMOKE else SETS):
        rows = gen_rows(op, na, nb, n, rng); LAST = na + nb + 15; nm0 = f"{na}{op}{nb}"
        PG = {"everywhere": list(range(64)), "prompt tokens": list(range(LAST)), "answer positions": list(range(LAST, 64)), "operand tokens": list(range(6, LAST - 8))}
        def with_delta(sel, pos, sign):
            pm = torch.zeros(64, 1, device=dev); pm[pos] = sign
            return lambda Tn: [mod(n_).register_forward_hook(lambda m, i, o, n_=n_: o + F.linear(i[0], Dw[n_]) * pm[: o.shape[1]]) for n_ in sel]
        def summ(fmk=None):
            a = agg(rows, *tf_all(rows, fmk)); return {sg: {k: v[0] for k, v in a[sg].items() if k[0] in "ip" or k in ("exact", "sign", "alltok")} for sg in ("pos", "neg") if sg in a}
        for basek, sign in (("base", 1.0), (f"G{s}", -1.0)):
            set_model(basek); res["runs"][f"{nm0} | {basek} plain"] = summ()
            for pg, pos in PG.items():
                for lrn, (a_, b_) in {"all": (0, 24), "0-7": (0, 8), "8-15": (8, 16), "16-23": (16, 24)}.items():
                    if SMOKE and lrn != "all": continue
                    if pg in ("everywhere", "operand tokens") and lrn != "all": continue
                    nm = f"{nm0} | {basek}{'+' if sign > 0 else '-'}(G{s}-base) at {pg} | layers {lrn}"
                    res["runs"][nm] = summ(with_delta([n_ for n_ in names if a_ <= LAYER[n_] < b_], pos, sign)); log("train", nm, res["runs"][nm])
    dump("gen_train" + GTAG, res)

# ================================================================== align: do the fetch heads still find the right place at every length
AL_H = [(16, 11), (16, 7), (16, 0), (16, 8), (16, 6), (16, 10), (14, 13), (22, 0)]
AL = [("-", d, d, False) for d in (3, 4, 5, 6, 7, 8)] + [("-", 5, 5, True), ("-", 6, 6, True)] + [("-", x, y, False) for x, y in ((5, 3), (3, 5), (7, 4), (4, 7))] \
    + [("+", d, d, False) for d in (3, 4, 5, 6, 7, 8)] + [("+", x, y, False) for x, y in ((5, 3), (3, 5), (7, 4), (4, 7))]
def stage_align():
    rng = random.Random(101); n = 100 if SMOKE else 600
    res = {"n": n, "heads": [f"{l}.{h}" for l, h in AL_H], "cols": ["a.p", "a.p-1", "a.p+1", "b.p", "b.p-1", "b.p+1", "all a digits", "all b digits", "b units", "earlier answer tokens"], "models": {},
           "note": "per set, sign and place p of the answer digit: accuracy, what the wrong digits are (the right digit of the place one higher / one lower, or the digit the other order of the operands would give), and the attention of the named heads from P to the operand digits"}
    sets = {f"{na}{op}{nb}{' near' if near else ''}": gen_rows(op, na, nb, n, rng, near) for op, na, nb, near in (AL[::5] if SMOKE else AL)}
    C.attn_from = 0
    for key in (MW[:1] if SMOKE else MW):
        set_model(key); res["models"][key] = {}
        for nm, rows in sets.items():
            G = defaultdict(lambda: defaultdict(list)); by = defaultdict(list)
            for i, r in enumerate(rows): by[(len(r["ids"]), len(r["ans"]))].append(i)
            for (T0_, _), idx in sorted(by.items()):
                for j in range(0, len(idx), 200):
                    ii = idx[j:j + 200]; ids = torch.tensor([rows[i]["ids"] + rows[i]["ans"] for i in ii], device=dev); Tn = ids.shape[1]
                    C.mask = torch.full((Tn, Tn), float("-inf"), device=dev).triu(1)[None, None]; C.save_attn = {}
                    try: out = model.model(input_ids=ids); att = {lh: C.save_attn[lh[0]][:, lh[1]].float().cpu() for lh in AL_H}
                    finally: C.save_attn = None
                    pr = model.lm_head(out.last_hidden_state[:, T0_ - 1:-1])[:, :, DIG].argmax(-1).tolist()
                    for k, i in enumerate(ii):
                        r = rows[i]; neg, Lr, c, na, nb, LAST = r["neg"], r["Lr"], r["c"], r["na"], r["nb"], r["LAST"]; L = max(na, nb); w = (10 ** L - r["m"]) % 10 ** L
                        ta = lambda q: 6 + na - 1 - q if 0 <= q < na else None; tb = lambda q: 7 + na + nb - 1 - q if 0 <= q < nb else None
                        for a_i in range(Lr):
                            pl = Lr - 1 - a_i; P = LAST + neg + a_i; pd = pr[k][neg + a_i]; g = G[f"{('neg' if neg else 'pos') if '-' in nm else ('a<b' if I(r['da']) < I(r['db']) else 'a>b')}|p{pl}"]; g["acc"].append(pd == c[a_i])
                            if pd != c[a_i]:
                                g["err: digit of place p+1"].append(a_i >= 1 and pd == c[a_i - 1]); g["err: digit of place p-1"].append(a_i + 1 < Lr and pd == c[a_i + 1])
                                g["err: +-1"].append((pd - c[a_i]) % 10 in (1, 9))
                                if "-" in nm: g["err: digit of the other order"].append(pd == (w // 10 ** pl) % 10)
                            for lh in AL_H:
                                at = att[lh][k, P]; v = [float(at[t]) if t is not None else 0.0 for t in (ta(pl), ta(pl - 1), ta(pl + 1), tb(pl), tb(pl - 1), tb(pl + 1))]
                                g[f"{lh[0]}.{lh[1]}"].append(v + [float(at[6:6 + na].sum()), float(at[7 + na:7 + na + nb].sum()), float(at[6 + na + nb]), float(at[LAST + 1:P + 1].sum())])
                    del out
            res["models"][key][nm] = {gk: {kk: ([R(np.mean(v), 4), len(v)] if not isinstance(v[0], list) else [R(x, 3) for x in np.mean(v, 0)]) for kk, v in g.items()} for gk, g in G.items()}
            log("align", key, nm, {gk: g["acc"][0] for gk, g in res["models"][key][nm].items()})
        dump("gen_align" + GTAG, res)
    C.attn_from = 15

# ================================================================== verdict: is "the answer is negative" still decided correctly at other lengths
def stage_verdict():
    """LD = logit("-") minus the best digit logit at the position that writes the first answer token; AUC of negative against positive results."""
    rng = random.Random(111); n = 100 if SMOKE else 600; res = {"n": n, "models": {}, "note": "LD at the first answer position, negative vs positive results; near = operands share leading digits (shorter result)"}
    sets = {f"{d}-{d}{' near' if near else ''}": gen_rows("-", d, d, 2 * n, rng, near) for d, near in ([(4, False), (7, False)] if SMOKE else [(d, False) for d in range(2, 9)] + [(d, True) for d in (4, 5, 6)])}
    for x, y in ((5, 3), (3, 5), (7, 4), (4, 7)): sets[f"{x}-{y}"] = gen_rows("-", x, y, n, rng)
    for key in ["base"] + [f"G{s}" for s in GS]:
        set_model(key); r = {}
        for nm, rows in sets.items():
            v = {0: [], 1: []}
            for j in range(0, len(rows), 300):
                rr = rows[j:j + 300]
                for T0_ in sorted({len(x["ids"]) for x in rr}):
                    sub = [x for x in rr if len(x["ids"]) == T0_]; l = ld(fwd(torch.tensor([x["ids"] for x in sub], device=dev))[0]).float().cpu().tolist()
                    for x, y in zip(sub, l): v[x["neg"]].append(y)
            o = {"LD neg": R(np.mean(v[1]), 2) if v[1] else None, "LD pos": R(np.mean(v[0]), 2) if v[0] else None}
            if v[0] and v[1]:
                a = np.array(v[1])[:, None]; b = np.array(v[0])[None]; o["AUC"] = R(((a > b).mean() + 0.5 * (a == b).mean()), 4)
                th = (np.mean(v[1]) + np.mean(v[0])) / 2; o["acc at the midpoint"] = R((np.mean(np.array(v[1]) > th) + np.mean(np.array(v[0]) <= th)) / 2, 4)
            r[nm] = o
        res["models"][key] = r; log("verdict", key, {k: (v.get("AUC"), v["LD neg"], v["LD pos"]) for k, v in r.items()})
    dump("gen_verdict" + GTAG, res)

# ================================================================== transplant: does a correct verdict repair the base model's digits on long negative results
def stage_transplant():
    """Same prompt run through two models; pieces of one run are put into the other at hidden index 14 (the input of layer 14, where head 14.13
    copies the verdict from b's digits to the answer positions). Also steering inside one model along its own verdict direction at b's units digit."""
    rng = random.Random(121); n = 60 if SMOKE else 500; HL = 14; DS = (5, 7) if SMOKE else (4, 5, 6, 7, 8)
    res = {"n": n, "hidden index": HL, "runs": {}, "note": "per set and sign: digit accuracy (answer teacher-forced), share of wrong digits that equal the digit of the other order, mean LD at the first answer position; AUC of LD"}
    sets = {f"{d}-{d}": gen_rows("-", d, d, 2 * n, rng) for d in DS}
    def batches(rows):
        by = defaultdict(list)
        for i, r in enumerate(rows): by[(len(r["ids"]), len(r["ans"]))].append(i)
        for (T0_, _), idx in sorted(by.items()):
            for j in range(0, len(idx), 250): yield T0_, idx[j:j + 250]
    def run(rows, mk=None, keep=None):
        N = len(rows); pr = [None] * N; ldv = [0.0] * N
        for T0_, ii in batches(rows):
            ids = torch.tensor([rows[i]["ids"] + rows[i]["ans"] for i in ii], device=dev); Tn = ids.shape[1]
            C.mask = torch.full((Tn, Tn), float("-inf"), device=dev).triu(1)[None, None]; hk, pz = mk(ii, T0_, Tn) if mk else ([], {})
            C.patch_z = pz
            if keep is not None: C.save_z = {}
            try: out = model.model(input_ids=ids, output_hidden_states=keep is not None)
            finally:
                for h in hk: h.remove()
                C.patch_z = {}
            if keep is not None:
                hs = out.hidden_states[HL]; z = C.save_z[14]; C.save_z = None
                for k, i in enumerate(ii): keep[i] = (hs[k].clone(), z[k].clone())
            lg = model.lm_head(out.last_hidden_state[:, T0_ - 1:-1]); l0 = lg[:, 0]; ldl = (l0[:, MINUS] - l0[:, DIG].max(1).values).float().tolist(); p = lg[:, :, DIG].argmax(-1).tolist()
            for k, i in enumerate(ii): pr[i] = p[k]; ldv[i] = ldl[k]
            del out, lg
        return pr, ldv
    def summ(rows, pr, ldv):
        o = {}; per = {0: [], 1: []}
        for neg in (0, 1):
            acc, oth, lds = [], [], []
            for r, p, l in zip(rows, pr, ldv):
                if r["neg"] != neg: continue
                L = max(r["na"], r["nb"]); w = (10 ** L - r["m"]) % 10 ** L; lds.append(l); ok = [p[neg + a_i] == c for a_i, c in enumerate(r["c"])]; acc += ok; per[neg].append((l, float(np.mean(ok))))
                oth += [p[neg + a_i] == (w // 10 ** (r["Lr"] - 1 - a_i)) % 10 for a_i, c in enumerate(r["c"]) if p[neg + a_i] != c]
            o["neg" if neg else "pos"] = {"digit acc": R(np.mean(acc), 4), "other order": R(np.mean(oth), 3) if oth else None, "LD": R(np.mean(lds), 2), "n": len(lds)}
            srt = sorted(per[neg]); k = len(srt) // 3; o["neg" if neg else "pos"]["digit acc by LD third (low, mid, high)"] = [R(np.mean([x[1] for x in srt[a:b]]), 3) for a, b in ((0, k), (k, 2 * k), (2 * k, len(srt)))]
        a = np.array([x[0] for x in per[1]])[:, None]; b = np.array([x[0] for x in per[0]])[None]; o["AUC"] = R((a > b).mean() + .5 * (a == b).mean(), 4)
        return o
    dd = lambda T0_: (T0_ - 16) // 2
    POS = {"b's units digit": lambda T0_: [6 + 2 * dd(T0_)], "b's first digit": lambda T0_: [7 + dd(T0_)], "all digits of b": lambda T0_: list(range(7 + dd(T0_), 7 + 2 * dd(T0_))),
           "all digits of a and the operator": lambda T0_: list(range(6, 7 + dd(T0_))), "the template after b": lambda T0_: list(range(7 + 2 * dd(T0_), T0_)), "all prompt tokens": lambda T0_: list(range(6, T0_))}
    def mk_resid(src, posf):
        def mk(ii, T0_, Tn):
            S = torch.stack([src[i][0] for i in ii]); pos = posf(T0_)
            def f(h): h = h.clone(); h[:, pos] = S[:, pos].to(h.dtype); return h
            return [layer_hook(HL - 1, f)], {}
        return mk
    def mk_z(src, head):
        def mk(ii, T0_, Tn):
            S = torch.stack([src[i][1] for i in ii]); return [], {14: [(slice(None) if head is None else slice(head * HD, (head + 1) * HD), list(range(T0_ - 1, Tn)), S)]}
        return mk
    def direction(keep, rows):          # the model's own verdict direction at b's units digit, from the 5-digit set
        T0_ = len(rows[0]["ids"]); q = POS["b's units digit"](T0_)[0]; X = torch.stack([keep[i][0][q].float() for i in range(len(rows))]); y = torch.tensor([r["neg"] for r in rows], device=dev).bool()
        d = X[y].mean(0) - X[~y].mean(0); dh = d / d.norm(); pj = X @ dh; return dh, {1: pj[y].mean().item(), 0: pj[~y].mean().item()}
    def mk_steer(dh, lv, rows, wrong=False, along=None):
        def mk(ii, T0_, Tn):
            q = POS["b's units digit"](T0_)[0]; tg = torch.tensor([lv[r_ ^ int(wrong)] for r_ in (rows[i]["neg"] for i in ii)], device=dev); u = dh if along is None else along
            def f(h): h = h.clone(); v = h[:, q].float(); h[:, q] = (v + (tg - v @ dh)[:, None] * u).to(h.dtype); return h
            return [layer_hook(HL - 1, f)], {}
        return mk
    def rec(nm, name, rows, mk=None, keep=None):
        o = summ(rows, *run(rows, mk, keep)); res["runs"][f"{nm} | {name}"] = o; log("transplant", nm, name, {k: (v["digit acc"], v["other order"]) for k, v in o.items() if isinstance(v, dict)}, "AUC", o["AUC"]); return o
    KB, KG = {nm: {} for nm in sets}, {nm: {} for nm in sets}
    set_model("base")
    for nm, rows in sets.items(): rec(nm, "base plain", rows, keep=KB[nm])
    set_model("G50")
    for nm, rows in sets.items(): rec(nm, "G50 plain", rows, keep=KG[nm])
    dG, lG = direction(KG["5-5"], sets["5-5"])
    for nm, rows in sets.items():
        for pn in ("b's units digit", "all digits of b", "all prompt tokens"): rec(nm, f"G50 with base's residual at {pn}", rows, mk_resid(KB[nm], POS[pn]))
        rec(nm, "G50 with base's attention layer 14 output at the answer positions", rows, mk_z(KB[nm], None))
        rec(nm, "G50, own verdict direction at b's units digit set to the WRONG class", rows, mk_steer(dG, lG, rows, wrong=True))
    set_model("base"); dB, lB = direction(KB["5-5"], sets["5-5"]); g = torch.Generator(device="cpu").manual_seed(5); rd = torch.randn(dB.shape[0], generator=g).to(dev); rd = rd - (rd @ dB) * dB; rd = rd / rd.norm()
    res["direction"] = {"base levels (neg, pos)": [R(lB[1], 2), R(lB[0], 2)], "G50 levels (neg, pos)": [R(lG[1], 2), R(lG[0], 2)], "cos(base, G50)": R((dB @ dG).item(), 3)}; log("transplant directions", res["direction"])
    for nm, rows in sets.items():
        for pn in POS: rec(nm, f"base with G50's residual at {pn}", rows, mk_resid(KG[nm], POS[pn]))
        rec(nm, "base with G50's attention layer 14 output at the answer positions", rows, mk_z(KG[nm], None))
        rec(nm, "base with G50's head 14.13 output at the answer positions", rows, mk_z(KG[nm], 13))
        rec(nm, "base, own verdict direction at b's units digit set to the RIGHT class", rows, mk_steer(dB, lB, rows))
        rec(nm, "base, own verdict direction at b's units digit set to the WRONG class", rows, mk_steer(dB, lB, rows, wrong=True))
        rec(nm, "base, the same shift along a random direction", rows, mk_steer(dB, lB, rows, along=rd))
    dump("gen_transplant" + GTAG, res)

for st in ST:
    log("=== gen stage", st); {"beh": stage_beh, "where": stage_where, "spec": stage_spec, "train": stage_train, "align": stage_align, "verdict": stage_verdict, "transplant": stage_transplant}[st](); set_model("base")
log("GEN ALL DONE")
