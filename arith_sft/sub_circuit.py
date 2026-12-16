"""The rest of subtraction: how the digits of |a-b| are computed, where, and what training adds. Follow-up to sign_circuit.py (the minus sign).

Prompts: "what is a-b", two 4-digit numbers with a 4-digit result (|a-b| >= 1000), so answer digit j lines up with digit place j.
The answer is teacher-forced: prompt + ["-"] + c_1 c_2 c_3 c_4. P_j = 22 + j + neg is the position that predicts answer digit j.
    hi, lo   the larger and the smaller number           c_j   digit j of |a-b| = (hi_j - lo_j - bin_j) mod 10
    bin_j    borrow into place j = [hi_(j+1..4) < lo_(j+1..4)]          d_j   (b_j - a_j) mod 10, the "clock" code found at b_j in the sign study
    so c_j = (d_j - bin_j) mod 10 when a < b, and (-d_j - bin_j) mod 10 when a > b.

Stages (python sub_circuit.py OUT stage ...):
  beh     teacher-forced accuracy of every answer digit by model (base, G3, G6, G12, G50), sign and borrow; kinds of error; the answer run
          with the wrong sign prefix (does the digit computation follow the written "-" or the internal verdict)
  where   pairs of prompts that differ in one operand digit and change one answer digit (the digit itself: digA / digB, or the borrow: bor,
          borc = borrow through a tied place, or the sign: sgnA / sgnB = the first digit of a / b changes and flips which number is larger): residual patch map, head / MLP swaps at P_j and upstream, value patching on attention edges,
          attention patterns. Models base, G6, G50
  feat    are the comparator's codes at b_k (step, equal flag, clock) used by the digits: remove them at b_k and measure every answer digit;
          transplant the code of another a_k and see whether the answer digit follows; flip the sign verdict at b_1
  probe   "predictor and analyse": linear probes for c_j, d_j, the borrow and the sign at P_j, at the operand tokens and at the template
          tokens, by layer; Gram matrices of the class means at P_j (is the answer digit on a circle)
  train   the weight change of training (G50 - base, G6 - base) applied only at some positions, layers or module types
Outputs: OUT/sub_<stage>.json. Env as sign_circuit.py (SMOKE, SC_G, SC_TF32, SC_UPLOAD).
"""
import sys, os
_av = sys.argv[:]; sys.argv = [_av[0], _av[1]]
from sign_circuit import *          # model, G files, accuracy check, own attention forward, patching helpers
SUB = _av[2:] or ["beh", "where", "feat", "probe", "train"]
M3 = [k for k in os.environ.get("SUB_M", "base,G6,G50").split(",") if k == "base" or int(k[1:]) in GS]          # SUB_M=G50 SUB_TAG=_G50: one model per pod
if SMOKE: M3 = M3[:2]
unit = lambda v: v / v.norm()
I4 = lambda d: int("".join(map(str, d)))
def info(a, b):
    A, B = I4(a), I4(b); neg = int(A < B); hi, lo = (b, a) if neg else (a, b); m = abs(A - B)
    return neg, [int(x) for x in f"{m:04d}"], [int(hi[j + 1:] < lo[j + 1:]) for j in range(4)], m
def srow(a, b):
    neg, c, bn, m = info(a, b); assert m >= 1000
    r = row(I4(a), I4(b), da=list(a), db=list(b), c=c, bin=bn, comp=[int(x) for x in f"{10000 - m:04d}"]); assert len(r["ids"]) == 24 and r["neg"] == neg
    r["ans"] = ([MINUS] if neg else []) + [DIG[x] for x in c]; return r
rdig = lambda rng: [rng.randint(1 if i == 0 else 0, 9) for i in range(4)]
def beh_rows(n):
    rng = random.Random(31); out = {0: [], 1: []}
    while min(len(out[0]), len(out[1])) < n // 2:
        a, b = rdig(rng), rdig(rng)
        if abs(I4(a) - I4(b)) < 1000: continue
        r = srow(a, b)
        if len(out[r["neg"]]) < n // 2: out[r["neg"]].append(r)
    return out[0] + out[1]          # positive answers first, then negative answers
tens = lambda rows, k: torch.tensor([r[k] for r in rows], device=dev)

# ------------------------------------------------------------------ teacher-forced passes
def tf_run(ids, fmk=None, bs=500, hs=None, full=True):
    """ids [N, T]. Digit logits [N, T-23, 10], argmax over the vocabulary [N, T-23] and the logit of "-" [N, T-23] at positions 23..T-1.
    fmk(slice) -> hook handles for that batch. hs: function(hidden_states tuple, slice) called per batch. full=False: only the digit and "-" logits (fast, argmax is zeros)."""
    Tn = ids.shape[1]; C.mask = torch.full((Tn, Tn), float("-inf"), device=dev).triu(1)[None, None]; Dg, Am, Mn = [], [], []
    for i in range(0, len(ids), bs):
        sl = slice(i, i + bs); hk = fmk(sl) if fmk else []
        try: out = model.model(input_ids=ids[sl], output_hidden_states=hs is not None)
        finally:
            for h in hk: h.remove()
        if hs is not None: hs(out.hidden_states, sl)
        if full: lg = model.lm_head(out.last_hidden_state[:, 23:]); Dg.append(lg[:, :, DIG]); Am.append(lg.argmax(-1)); Mn.append(lg[:, :, MINUS])
        else: lg = out.last_hidden_state[:, 23:] @ model.lm_head.weight[DIG + [MINUS]].T; Dg.append(lg[:, :, :10]); Am.append(torch.zeros(lg.shape[:2], dtype=torch.long, device=dev)); Mn.append(lg[:, :, 10])
        del lg, out
    return torch.cat(Dg), torch.cat(Am), torch.cat(Mn)
def tf_eval(rows, fmk=None, hs=None, full=True):
    """Digit logits [N, 4, 10] at the positions that predict the four answer digits, whether the argmax over the whole vocabulary is right [N, 4], LD at position 23.
    fmk(row index tensor) -> hook handles; hs(hidden_states, row index tensor, neg)."""
    N = len(rows); dig = torch.zeros(N, 4, 10, device=dev); fl = torch.zeros(N, 4, dtype=torch.bool, device=dev); L = torch.zeros(N, device=dev)
    for neg in (0, 1):
        ii = [i for i, r in enumerate(rows) if r["neg"] == neg]
        if not ii: continue
        idx = torch.tensor(ii, device=dev); ids = torch.tensor([rows[i]["ids"] + rows[i]["ans"][:-1] for i in ii], device=dev)
        Dg, Am, Mn = tf_run(ids, (lambda sl: fmk(idx[sl])) if fmk else None, hs=(lambda H, sl: hs(H, idx[sl], neg)) if hs else None, full=full)
        dig[idx] = Dg[:, neg:neg + 4]; fl[idx] = Am[:, neg:neg + 4] == torch.tensor([rows[i]["ans"][neg:] for i in ii], device=dev); L[idx] = Mn[:, 0] - Dg[:, 0].max(-1).values
    return dig, fl, L
def dstats(dig, Cc):
    """Prediction among the ten digits, whether it is right, margin = logit of the right digit minus the best other digit."""
    pred = dig.argmax(-1); g = dig.gather(2, Cc[..., None])[..., 0]; oth = dig.scatter(2, Cc[..., None], float("-inf")).max(-1).values
    return pred, pred == Cc, g - oth
def by_sign(x, NEG):          # mean over rows, [pos, neg]
    return [TL(x[~NEG].float().mean(0), 4), TL(x[NEG].float().mean(0), 4)]
def acc_table(ok, NEG, BN):
    """Accuracy per answer digit: [pos, neg] x 4, and split by the borrow into that place."""
    o = {"acc": by_sign(ok, NEG), "by_borrow": {}}
    for bv in (0, 1):
        o["by_borrow"][bv] = [[R(ok[(NEG == ng) & (BN[:, j] == bv), j].float().mean(), 4) for j in range(4)] for ng in (False, True)]
    return o

# ================================================================== stage beh
def stage_beh():
    n = 400 if SMOKE else 4000; rows = beh_rows(n); NEG = tens(rows, "neg").bool(); Cc = tens(rows, "c"); CP = tens(rows, "comp"); BN = tens(rows, "bin")
    res = {"n": n, "a": [r["a"] for r in rows], "b": [r["b"] for r in rows], "c": Cc.tolist(), "bin": BN.tolist(), "comp": CP.tolist(), "val": VAL, "models": {},
           "note": "rows: positive answers first. pred = argmax among the ten digit tokens at P_j; full = argmax over the vocabulary is the right digit"}
    wr_ids = {0: torch.tensor([r["ids"] + [MINUS] + r["ans"][:-1] for r in rows if not r["neg"]], device=dev),          # a > b prompts with a "-" forced in
              1: torch.tensor([r["ids"] + r["ans"][1:-1] for r in rows if r["neg"]], device=dev)}                         # a < b prompts with the "-" left out
    for key in ["base"] + [f"G{s}" for s in GS]:
        set_model(key); dig, full, L = tf_eval(rows); pred, ok, mg = dstats(dig, Cc)
        r = {"pred": pred.tolist(), "margin": TL(mg, 2), "full": full.int().tolist(), "ld": TL(L, 2), "digit": acc_table(ok, NEG, BN), "full_acc": by_sign(full, NEG),
             "margin_mean": by_sign(mg, NEG), "minus_rate": [R((L[~NEG] > 0).float().mean(), 4), R((L[NEG] > 0).float().mean(), 4)]}
        wp = {}
        for neg in (0, 1):
            Dg = tf_run(wr_ids[neg])[0]; Dg = Dg[:, 1:5] if neg == 0 else Dg[:, 0:4]; p = Dg.argmax(-1); sel = NEG == bool(neg)
            wp["neg prompts, no minus" if neg else "pos prompts, minus forced"] = {"pred": p.tolist(), "follows |a-b|": TL((p == Cc[sel]).float().mean(0), 4), "follows the complement 10000-|a-b|": TL((p == CP[sel]).float().mean(0), 4)}
        r["wrong_prefix"] = wp; res["models"][key] = r
        log(f"beh {key}: digit acc [pos, neg] {r['digit']['acc']} full {r['full_acc']} '-' rate {r['minus_rate']}; wrong prefix {[(k, v['follows |a-b|'], v['follows the complement 10000-|a-b|']) for k, v in wp.items()]}")
    dump("sub_beh", res)

# ================================================================== stage where
def runw(ids, resid=(), mlp=(), zp=None, block=None, vp=None):
    """As run_with, but returns the logits of the last position."""
    hk = []
    for l, pos, src in resid:
        def f(h, pos=pos, src=src): h = h.clone(); h[:, pos] = src[:, pos]; return h
        hk.append(layer_hook(l - 1, f))
    for l, pos, src in mlp:
        def f(m, i, o, pos=pos, src=src): o = o.clone(); o[:, pos] = src[:, pos]; return o
        hk.append(model.model.layers[l].mlp.register_forward_hook(f))
    C.patch_z = zp or {}; C.block = block or {}; C.vpatch = vp or {}
    try: lg, _ = fwd(ids)
    finally:
        for h in hk: h.remove()
        C.patch_z = {}; C.block = {}; C.vpatch = {}
    return lg
def sub_pairs(n):
    """Pairs with the same sign and the same answer digits before place j, whose answer digit j differs.
    digA / digB: a_j / b_j changes, no borrow changes. bor / borB: a_(j+1) / b_(j+1) changes and flips the borrow into j. borc: place j+1 is tied, a_(j+2) flips the borrow."""
    rng = random.Random(41); S = {}
    def gen(kind, j, neg):
        while True:
            a, b = rdig(rng), rdig(rng); a2, b2 = a[:], b[:]
            if kind == "digA": a2[j - 1] = rng.randint(1 if j == 1 else 0, 9)
            elif kind == "digB": b2[j - 1] = rng.randint(1 if j == 1 else 0, 9)
            elif kind == "bor": a2[j] = rng.randint(0, 9)
            elif kind == "borB": b2[j] = rng.randint(0, 9)
            elif kind == "sgnA": a2[0] = rng.randint(1, 9)
            elif kind == "sgnB": b2[0] = rng.randint(1, 9)
            else: b[j] = a[j]; b2[j] = a2[j]; a2[j + 1] = rng.randint(0, 9)
            if min(abs(I4(a) - I4(b)), abs(I4(a2) - I4(b2))) < 1000: continue
            n1, c1, bn1, _ = info(a, b); n2, c2, bn2, _ = info(a2, b2)
            if kind in SGN:          # only the first digit of one number changes and flips the sign: answer digit j >= 2 can change only through "which number is larger"
                if n1 != neg or n2 == neg or c1[j - 1] == c2[j - 1]: continue
                return srow(a, b), srow(a2, b2)
            if n1 != neg or n2 != neg or c1[j - 1] == c2[j - 1] or c1[:j - 1] != c2[:j - 1]: continue
            if kind in ("digA", "digB"):
                if bn1 != bn2 or c1[j:] != c2[j:]: continue
            else:
                if bn1[j - 1] == bn2[j - 1]: continue
                if kind in ("bor", "borB") and (a[j] == b[j] or a2[j] == b2[j]): continue
            return srow(a, b), srow(a2, b2)
    for neg in (0, 1):
        for kind, js in (("digA", (1, 2, 3, 4)), ("digB", (1, 2, 3, 4)), ("bor", (1, 2, 3)), ("borB", (1, 2, 3)), ("borc", (1, 2))):
            for j in js: S[(kind, j, neg)] = [gen(kind, j, neg) for _ in range(n)]
    for neg in (0, 1):
        for kind in SGN:
            for j in (2, 4): S[(kind, j, neg)] = [gen(kind, j, neg) for _ in range(n)]
    return S
SGN = ("sgnA", "sgnB")
FIXH = [(8, 7), (9, 11), (10, 2), (12, 8), (14, 13), (14, 5), (14, 12)]
def where_cond(pairs, kind, j, neg):
    sgn = kind in SGN; P = 23 + j if sgn else 22 + j + neg; Tn = P + 1; X = [p[0] for p in pairs]; Y = [p[1] for p in pairs]
    if sgn: mk = lambda rs: torch.tensor([r["ids"] + [MINUS] + [DIG[x] for x in x0["c"][:j - 1]] for r, x0 in zip(rs, X)], device=dev)          # both prompts get "-" and the clean prompt's earlier answer digits: they differ in one operand token only
    else: mk = lambda rs: torch.tensor([r["ids"] + r["ans"][:j - 1 + neg] for r in rs], device=dev)
    idX, idY = mk(X), mk(Y); assert idX.shape[1] == Tn
    tX = torch.tensor([DIG[r["c"][j - 1]] for r in X], device=dev); tY = torch.tensor([DIG[r["c"][j - 1]] for r in Y], device=dev)
    met = lambda lg: lg.gather(1, tX[:, None])[:, 0] - lg.gather(1, tY[:, None])[:, 0]
    cX, cY = cache_run(idX), cache_run(idY); mX, mY = met(cX["lg"]), met(cY["lg"]); gap = (mX - mY).mean()
    sh = lambda lg: R(((mX - met(lg)).mean() / gap), 4)
    dg = lambda c, t: R((torch.tensor(DIG, device=dev)[c["lg"][:, DIG].argmax(-1)] == t).float().mean(), 4)
    o = {"example": [X[0]["q"], Y[0]["q"], X[0]["c"], Y[0]["c"]], "P": P, "gap": R(gap), "metric clean, corrupted": [R(mX.mean()), R(mY.mean())], "digit acc clean, corrupted": [dg(cX, tX), dg(cY, tY)]}
    lite = kind == "borc"; LR_ = [1, 12] if SMOKE else range(1, 24); LH_ = [0, 14] if SMOKE else range(NL); LU = [9] if SMOKE else range(0, 16)
    o["resid_cols"] = list(range(6, Tn)); o["resid"] = {l: [sh(runw(idX, resid=[(l, [p], cY["hid"][l])])) for p in range(6, Tn)] for l in LR_}
    Hd = torch.zeros(NL, NH)
    for l in LH_:
        for h in range(NH): Hd[l, h] = sh(runw(idX, zp={l: [(HS(h), P, cY["z"][l])]}))
    o["head_at_P"] = TL(Hd, 4); top = Hd.abs().flatten().argsort(descending=True)[:10].tolist(); hl = sorted(set([(i // NH, i % NH) for i in top] + FIXH))
    o["attn_from_P"] = {f"{l}.{h}": TL(cX["attn"][l][:, h, P - 6].mean(0), 3) for l, h in hl}
    if not lite:
        o["mlp_at_P"] = {l: sh(runw(idX, mlp=[(l, [P], cY["mlp"][l])])) for l in LH_}
        o["attn_layer_at_P"] = {l: sh(runw(idX, zp={l: [(slice(0, DM), P, cY["z"][l])]})) for l in LH_}
    if not lite:
        U = {"a_j": 5 + j, "token after a_j": 6 + j, "b_j": 10 + j, "b4": 14, "im_end": 15}
        if j < 4: U["b_(j+1)"] = 11 + j; U["token after a_(j+1)"] = 7 + j
        if P > 23: U["LAST"] = 23
        if sgn: U = {"a_1": 6, "token after a_1": 7, "b_1": 11, "b_2": 12, "b4": 14, "im_end": 15, "LAST": 23, "the '-' token": 24}
        o["up_pos"] = U
        o["up_mlp"] = {nm: {l: sh(runw(idX, mlp=[(l, [p], cY["mlp"][l])])) for l in LU} for nm, p in U.items()}
        o["up_attn"] = {nm: {l: sh(runw(idX, zp={l: [(slice(0, DM), p, cY["z"][l])]})) for l in LU} for nm, p in U.items()}
        if sgn:          # which heads carry the sign: at b_1 (compare), at b_4 (collect) and at position 23 (where the "-" is decided)
            o["up_head_multi"] = {}
            for nm, pp, ls in (("b_1", 11, range(6, 14)), ("b4", 14, range(8, 16)), ("LAST", 23, range(12, 20))):
                Hm = torch.zeros(NL, NH)
                for l in ([ls[1]] if SMOKE else ls):
                    for h in range(NH): Hm[l, h] = sh(runw(idX, zp={l: [(HS(h), pp, cY["z"][l])]}))
                o["up_head_multi"][nm] = TL(Hm, 4)
        pm = {"digA": 10 + j, "digB": min(11 + j, 15), "bor": 11 + j, "borB": 12 + j, "sgnA": 11, "sgnB": 14}[kind]; Hu = torch.zeros(14, NH)
        for l in ([] if sgn else [9] if SMOKE else range(6, 14)):
            for h in range(NH): Hu[l, h] = sh(runw(idX, zp={l: [(HS(h), pm, cY["z"][l])]}))
        o["up_head_pos"] = pm; o["up_head"] = TL(Hu, 4)
        VP = lambda dests, srcs, layers=range(NL): {l: [(slice(0, NH), dests, srcs, cY["v"][l])] for l in layers}; ve = lambda d, s, **kw: sh(runw(idX, vp=VP(d, s, **kw)))
        A_, B_, TPL_ = [6, 7, 8, 9, 10], [11, 12, 13, 14], list(range(15, 23)); late = list(range(15, Tn)); mid = list(range(15, P)); E = {}
        E["P reads a_j"] = ve([P], [5 + j]); E["P reads the token after a_j"] = ve([P], [6 + j]); E["P reads b_j"] = ve([P], [10 + j])
        if j < 4: E["P reads b_(j+1)"] = ve([P], [11 + j]); E["P reads a_(j+1)"] = ve([P], [6 + j])
        E["P reads a digits and the operator"] = ve([P], A_); E["P reads b digits"] = ve([P], B_); E["P reads the template (15-22)"] = ve([P], TPL_)
        if P > 23: E["P reads position 23 and earlier answer tokens"] = ve([P], list(range(23, P)))
        E["b digits read a/op"] = ve(B_, A_); E["positions from 15 on read a/op"] = ve(late, A_); E["positions from 15 on read b digits"] = ve(late, B_)
        E["positions 15..P-1 read the operands"] = ve(mid, A_ + B_); E["P reads everything before it"] = ve([P], list(range(0, P)))
        if sgn:
            E = {"P reads a_1": ve([P], [6]), "P reads b_1": ve([P], [11]), "P reads a_1 and b_1": ve([P], [6, 11]), "P reads b_4": ve([P], [14]), "P reads a digits and the operator": ve([P], A_), "P reads b digits": ve([P], B_),
                 "P reads the template (15-22)": ve([P], TPL_), "P reads position 23": ve([P], [23]), "P reads the '-' token": ve([P], [24]), "P reads everything before it": ve([P], list(range(0, P))),
                 "b digits read a/op": ve(B_, A_), "position 23 reads the operands": ve([23], A_ + B_), "positions 23..P-1 read the operands": ve(list(range(23, P)), A_ + B_), "positions 15..P-1 read the operands": ve(mid, A_ + B_),
                 "positions from 15 on read a/op": ve(late, A_), "positions from 15 on read b digits": ve(late, B_), "positions from 15 on read b_4": ve(late, [14]), "positions from 15 on read a_1 and b_1": ve(late, [6, 11])}
            if P > 25: E["P reads earlier answer digits"] = ve([P], list(range(25, P)))
        o["edge"] = E; o["edge_layer"] = {l: [ve([P], A_ + B_, layers=[l]), ve([P], mid, layers=[l])] for l in LH_}; o["edge_layer_cols"] = ["P reads the operands", "P reads positions 15..P-1"]
    return o
KINDS = [k for k in os.environ.get("SUB_KINDS", "").split(",") if k]          # SUB_KINDS=sgnA,sgnB: only these kinds of pair
def stage_where():
    S = sub_pairs(16 if SMOKE else 80); res = {"n": len(next(iter(S.values()))), "models": {}, "note": "shares = part of the logit gap between the two candidate digits at P_j that moves when the named spot is taken from the other prompt"}
    C.attn_from = 6
    for key in M3:
        set_model(key); r = {}
        for (kind, j, neg), pairs in S.items():
            if SMOKE and not (j == 2 and neg): continue
            if KINDS and kind not in KINDS: continue
            o = where_cond(pairs, kind, j, neg); r[f"{kind}|{j}|{'neg' if neg else 'pos'}"] = o
            top = torch.tensor(o["head_at_P"]).flatten().argsort(descending=True)[:5].tolist()
            log(f"where {key} {kind} digit {j} {'neg' if neg else 'pos'}: gap {o['gap']}, acc {o['digit acc clean, corrupted']}, top heads at P {[(f'{i // NH}.{i % NH}', o['head_at_P'][i // NH][i % NH]) for i in top]}; edges {o.get('edge')}")
        res["models"][key] = r; dump("sub_where" + os.environ.get("SUB_TAG", ""), res)
    C.attn_from = 15

# ================================================================== stage feat
def stage_feat():
    n = 400 if SMOKE else 2000; rows = beh_rows(n); N = len(rows); NEG = tens(rows, "neg").bool(); Cc = tens(rows, "c"); CP = tens(rows, "comp"); BN = tens(rows, "bin"); DA = tens(rows, "da"); DB = tens(rows, "db")
    ids24 = tens(rows, "ids"); LLS = (12,) if SMOKE else (10, 12, 14); res = {"n": N, "layers": list(LLS), "models": {},
        "note": "directions are taken from the table of the residual stream at b_k over (a_k, b_k) on these prompts (earlier digits are usually already decided), b_k's own part removed"}
    rng = random.Random(51); A2 = DA.clone(); C2 = Cc.clone(); VAL2 = torch.zeros(N, 4, dtype=torch.bool, device=dev)          # transplant targets: another a_k that changes answer digit k only
    for i, r in enumerate(rows):
        for k in range(4):
            for _ in range(20):
                a2 = r["da"][:]; a2[k] = rng.randint(1 if k == 0 else 0, 9)
                if a2[k] == r["da"][k] or abs(I4(a2) - I4(r["db"])) < 1000: continue
                n2, c2, bn2, _ = info(a2, r["db"])
                if n2 == r["neg"] and bn2 == r["bin"] and c2[k] != r["c"][k] and all(c2[q] == r["c"][q] for q in range(4) if q != k):
                    A2[i, k] = a2[k]; C2[i, k] = c2[k]; VAL2[i, k] = True; break
    res["transplant_valid"] = TL(VAL2.float().mean(0), 3); gg = torch.Generator(device=dev).manual_seed(5)
    def summ(dig, L):
        pred, ok, mg = dstats(dig, Cc); o = acc_table(ok, NEG, BN); o["margin"] = by_sign(mg, NEG); o["minus_rate"] = [R((L[~NEG] > 0).float().mean(), 4), R((L[NEG] > 0).float().mean(), 4)]
        o["comp"] = by_sign(pred == CP, NEG); return o
    for key in M3:
        set_model(key); Hb = {}
        for li in LLS: Hb[li] = torch.cat([fwd(ids24[i:i + 1000], hs=True)[1][li][:, 11:15] for i in range(0, N, 1000)])
        r = {"none": summ(*tf_eval(rows, full=False)[::2]), "tables": {}, "ablate": {}, "transplant": {}, "flip": {}}
        for li in LLS:
            for k in range(1, 5):
                pk = 10 + k; X = Hb[li][:, k - 1]; mu = X.mean(0); off = 1 if k == 1 else 0; nl = 10 - off; cell = (DA[:, k - 1] - off) * nl + DB[:, k - 1] - off
                Mc, cnt = cellmeans(X, cell, nl * nl); miss = cnt == 0
                if miss.any(): Mc[miss] = Mc[~miss].mean(0)
                M3_ = (Mc - Mc.mean(0)).view(nl, nl, -1); Rt = (M3_ - M3_.mean(0, keepdim=True)).reshape(nl * nl, -1); TP = TPL[nl][0]
                e = lambda B, Rm: R(((B @ Rm) ** 2).sum() / nl ** 2, 4)
                vs, ve_ = (TP["step"] @ Rt)[0], (TP["eq"] @ Rt)[0]; Rr = Rt - TP["cmp3"].T @ (TP["cmp3"] @ Rt); Vc = TP["circ"] @ Rr
                B2 = torch.linalg.qr(torch.stack([vs, ve_]).T)[0].T; Vc = Vc - (Vc @ B2.T) @ B2
                def orth(V):
                    U, S_, Vh = torch.linalg.svd(V, full_matrices=False); return Vh[S_ > 1e-4 * S_.max()]
                Qs, Qe, Qc = unit(vs)[None], unit(ve_)[None], orth(Vc); Qall = orth(torch.cat([Qs, Qe, Qc])); Q10 = torch.linalg.svd(Rt, full_matrices=False)[2][:10]
                Qr = orth(torch.randn(Qc.shape[0], 896, device=dev, generator=gg)); Qr1 = unit(torch.randn(896, device=dev, generator=gg))[None]
                r["tables"][f"h{li}|b{k}"] = {"missing cells": int(miss.sum()), "R total": R((Rt * Rt).sum() / nl ** 2, 4), "equal": e(TP["eq"], Rt), "step": e(TP["step"], Rt), "any function of (b_k-a_k) mod 10": e(TP["circ"], Rt),
                                             "clock after equal and step are removed": e(TP["circ"], Rr), "four": [e(TP[f"four{f}"], Rr) for f in range(1, 6)], "b_k alone (for scale)": R(en(M3_.mean(0)), 4), "clock dims": int(Qc.shape[0]),
                                             "step read-out by b_k - a_k (cell means)": TL(torch.stack([(Mc - Mc.mean(0))[((torch.arange(nl * nl, device=dev) % nl) - (torch.arange(nl * nl, device=dev) // nl)) == dl_].mean(0) @ Qs[0] for dl_ in range(-(nl - 1), nl)]), 3)}
                def abl(Q):
                    def mkf(idx):
                        def f(h): h = h.clone(); x = h[:, pk]; h[:, pk] = x - ((x - mu) @ Q.T) @ Q; return h
                        return [layer_hook(li - 1, f)]
                    return mkf
                A_ = {}
                for nm, Q in (("step", Qs), ("equal", Qe), ("clock", Qc), ("step+equal+clock", Qall), ("top-10 of what b_k knows about a_k", Q10), ("random, as many as clock", Qr), ("random, 1", Qr1)):
                    dig, _, L = tf_eval(rows, abl(Q), full=False); A_[nm] = summ(dig, L)
                r["ablate"][f"h{li}|b{k}"] = A_
                # transplant: give b_k the code of another a_k (cell mean of the new cell minus cell mean of the own cell, inside a subspace)
                v = VAL2[:, k - 1]; cell2 = (A2[:, k - 1] - off) * nl + DB[:, k - 1] - off; Dl = Mc[cell2] - Mc[cell]; Dl[~v] = 0; T_ = {}
                for nm, Q in (("everything (cell-mean difference)", None), ("clock", Qc), ("step", Qs), ("equal", Qe), ("step+equal+clock", Qall), ("top-10", Q10), ("random, as many as clock", Qr)):
                    Dq = Dl if Q is None else (Dl @ Q.T) @ Q
                    def mkf(idx, Dq=Dq):
                        def f(h): h = h.clone(); h[:, pk] += Dq[idx]; return h
                        return [layer_hook(li - 1, f)]
                    dig, _, L = tf_eval(rows, mkf, full=False); p = dig[:, k - 1].argmax(-1)
                    T_[nm] = {"to the new digit": [R((p == C2[:, k - 1])[v & (NEG == ng)].float().mean(), 4) for ng in (False, True)], "stays": [R((p == Cc[:, k - 1])[v & (NEG == ng)].float().mean(), 4) for ng in (False, True)],
                              "share of the cell-mean difference": R(Dq.pow(2).sum() / Dl.pow(2).sum(), 4)}
                r["transplant"][f"h{li}|b{k}"] = T_
                if k == 1:          # flip the sign verdict at its source and watch the digits
                    mN, mP = X[NEG].mean(0), X[~NEG].mean(0); dm = mN - mP; F_ = {}
                    for nm, vec in (("class-mean swap", dm), ("along the step direction only", (dm @ Qs[0]) * Qs[0]), ("random direction, same size", dm.norm() * Qr1[0])):
                        sg = torch.where(NEG, -1.0, 1.0)
                        def mkf(idx, vec=vec):
                            def f(h): h = h.clone(); h[:, pk] += sg[idx, None] * vec; return h
                            return [layer_hook(li - 1, f)]
                        dig, _, L = tf_eval(rows, mkf, full=False); F_[nm] = summ(dig, L)
                    r["flip"][f"h{li}"] = F_
                log(f"feat {key} h{li} b{k}: tables {r['tables'][f'h{li}|b{k}']['step']}/{r['tables'][f'h{li}|b{k}']['equal']}/{r['tables'][f'h{li}|b{k}']['clock after equal and step are removed']}; none {r['none']['acc']}; ablate clock {A_['clock']['acc']} step {A_['step']['acc']} top-10 {A_['top-10 of what b_k knows about a_k']['acc']}; transplant {[(nm, t['to the new digit']) for nm, t in T_.items()]}")
        res["models"][key] = r; del Hb; torch.cuda.empty_cache(); dump("sub_feat", res)

# ================================================================== stage probe
def ls_probe(X, tg, tr, te, lam=0.01):
    """Least-squares one-hot classifiers on X [N, 896]. tg: name -> (labels, classes). Test accuracy per target."""
    Y = torch.cat([F.one_hot(l, n).double() for l, n in tg.values()], 1); Y = Y - Y[tr].mean(0); Xc = (X - X[tr].mean(0)).double(); A = Xc[tr].T @ Xc[tr]
    W = torch.linalg.solve(A + (lam * A.diagonal().mean() + 1e-6) * torch.eye(X.shape[1], device=dev, dtype=torch.float64), Xc[tr].T @ Y[tr]); Pr = Xc[te] @ W; o = 0; out = {}
    for k, (l, n) in tg.items(): out[k] = R((Pr[:, o:o + n].argmax(1) == l[te]).float().mean(), 3); o += n
    return out
def stage_probe():
    n = 400 if SMOKE else 4000; rows = beh_rows(n); N = len(rows); NEG = tens(rows, "neg").bool(); Cc = tens(rows, "c"); BN = tens(rows, "bin"); DA = tens(rows, "da"); DB = tens(rows, "db")
    Dm = (DB - DA) % 10; Sg = torch.sign(DB - DA) + 1; perm = torch.randperm(N, generator=torch.Generator().manual_seed(0)).to(dev); tr, te = perm[: 3 * N // 4], perm[3 * N // 4:]
    LT = list(range(0, 25, 2)); GL = [8, 12, 16, 18, 20, 22, 23]
    maj = lambda l, n_: R(torch.bincount(l[te], minlength=n_).max() / len(te), 3)
    tgP = lambda j: {"c_j": (Cc[:, j], 10), "d_j": (Dm[:, j], 10), "borrow into j": (BN[:, j], 2), "a_j": (DA[:, j], 10), "b_j": (DB[:, j], 10), "sign": (NEG.long(), 2), **({"c_(j+1)": (Cc[:, j + 1], 10)} if j < 3 else {})}
    tgO = {"sign": (NEG.long(), 2)}
    for k in range(4): tgO[f"d{k + 1}"] = (Dm[:, k], 10); tgO[f"s{k + 1}"] = (Sg[:, k], 3); tgO[f"c{k + 1}"] = (Cc[:, k], 10); tgO[f"bin{k + 1}"] = (BN[:, k], 2)
    res = {"n": N, "models": {}, "layers_template": LT, "gram_layers": GL, "majority_P": [{k: maj(*v) for k, v in tgP(j).items()} for j in range(4)], "majority_O": {k: maj(*v) for k, v in tgO.items()},
           "targets": "c_j answer digit, d_j = (b_j - a_j) mod 10, s_j = sign(b_j - a_j), borrow into j; hidden index 24 is after the final norm"}
    for key in M3:
        set_model(key); XP = torch.zeros(N, 25, 4, 896, device=dev); XO = torch.zeros(N, 17, 9, 896, device=dev); XT = torch.zeros(N, len(LT), 9, 896, device=dev)
        def grab(H, idx, neg):
            for j in range(4): XP[idx, :, j] = torch.stack([H[l][:, 23 + j + neg] for l in range(25)], 1)
            XO[idx] = torch.stack([H[l][:, 6:15] for l in range(17)], 1); XT[idx] = torch.stack([H[l][:, 15:24] for l in LT], 1)
        tf_eval(rows, hs=grab, full=False); r = {}
        r["P"] = [[ls_probe(XP[:, l, j], tgP(j), tr, te) for l in range(25)] for j in range(4)]
        r["O"] = [[ls_probe(XO[:, l, p], tgO, tr, te) for p in range(9)] for l in range(17)]
        r["T"] = [[ls_probe(XT[:, i, p], tgO, tr, te) for p in range(9)] for i in range(len(LT))]
        def gram(X, lab):
            Mc, _ = cellmeans(X, lab, 10); Mc = Mc - Mc.mean(0); return TL(Mc @ Mc.T, 2)
        SI = {ng: (NEG == ng).nonzero()[:, 0] for ng in (False, True)}
        r["gram"] = {f"{nm}|{'neg' if ng else 'pos'}|j{j + 1}": [gram(XP[SI[ng], l, j], lab[SI[ng], j]) for l in GL] for nm, lab in (("c", Cc), ("d", Dm), ("a", DA), ("b", DB)) for ng in (False, True) for j in range(4)}
        res["models"][key] = r; log(f"probe {key}: c_j at P_j by layer {[[r['P'][j][l]['c_j'] for l in (8, 12, 16, 20, 23)] for j in range(4)]}; borrow {[[r['P'][j][l]['borrow into j'] for l in (8, 12, 16, 20, 23)] for j in range(4)]}")
        del XP, XO, XT; torch.cuda.empty_cache(); dump("sub_probe", res)

# ================================================================== stage train
def stage_train():
    n = 400 if SMOKE else 2000; rows = beh_rows(n); NEG = tens(rows, "neg").bool(); Cc = tens(rows, "c"); BN = tens(rows, "bin"); res = {"n": n, "runs": {}}
    PG = {"everywhere": list(range(28)), "prompt (0-22)": list(range(23)), "answer positions (23 on)": list(range(23, 28)), "operands (6-14)": list(range(6, 15)), "template (15-22)": list(range(15, 23)),
          "a digits and the operator (6-10)": list(range(6, 11)), "b digits (11-14)": list(range(11, 15))}
    LRg = {"all": (0, 24), "0-7": (0, 8), "8-15": (8, 16), "16-23": (16, 24)}; TY = {"all": lambda n_: True, "attn": lambda n_: not ISMLP[n_], "mlp": lambda n_: ISMLP[n_]}
    def summ(fmk=None):
        dig, full, L = tf_eval(rows, fmk); pred, ok, mg = dstats(dig, Cc); o = acc_table(ok, NEG, BN); o["full_acc"] = by_sign(full, NEG); o["margin"] = by_sign(mg, NEG); o["minus_rate"] = [R((L[~NEG] > 0).float().mean(), 4), R((L[NEG] > 0).float().mean(), 4)]; return o
    for s in [x for x in (50, 6) if x in GS]:
        Dw = {n_: gf(s, n_) for n_ in names}
        def with_delta(sel, pos, sign):
            pm = torch.zeros(28, 1, device=dev); pm[pos] = sign
            return lambda idx: [mod(n_).register_forward_hook(lambda m, i, o, n_=n_: o + F.linear(i[0], Dw[n_]) * pm[: o.shape[1]]) for n_ in sel]
        for basek, sign in (("base", 1.0), (f"G{s}", -1.0)):
            set_model(basek); res["runs"][f"{basek} plain"] = summ()
            for pg, pos in PG.items():
                for lrn, (a, b) in LRg.items():
                    for tyn, tf in TY.items():
                        if (lrn != "all" and tyn != "all") or (SMOKE and not (lrn == "all" and tyn == "all")): continue
                        if pg in ("template (15-22)", "a digits and the operator (6-10)", "b digits (11-14)") and not (lrn == "all" and tyn == "all"): continue
                        nm = f"{basek}{'+' if sign > 0 else '-'}(G{s}-base) at {pg} | layers {lrn} | {tyn}"
                        res["runs"][nm] = summ(with_delta([n_ for n_ in names if a <= LAYER[n_] < b and tf(n_)], pos, sign)); log(f"train {nm}: {res['runs'][nm]['acc']} minus {res['runs'][nm]['minus_rate']}")
        del Dw; torch.cuda.empty_cache(); dump("sub_train", res)

for st in SUB:
    log("=== sub stage", st); {"beh": stage_beh, "where": stage_where, "feat": stage_feat, "probe": stage_probe, "train": stage_train}[st](); set_model("base")
log("SUB ALL DONE")
