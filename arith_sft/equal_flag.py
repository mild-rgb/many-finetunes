"""How is the "equal flag" (a_k == b_k, at b's digit k) computed and written in layers 8-11, by which neurons, from which heads, and who uses it?
Follow-up to sign_circuit.py (stage cmp) and mlp_trig.py (stage cmp). 4-digit minus 4-digit prompts, digit k = 1..4 from the left.

The flag of any quantity t(a_k, b_k) = mean over the cells a_k == b_k  -  mean over the cells a_k != b_k, every cell weighted equally. This contrast is zero for
f(a_k) + g(b_k), so it only sees what depends on BOTH digits. u[k][l] = unit vector of the flag of the residual stream at b_k, hidden index l (input of layer l).

Stages (python equal_flag.py OUT stage ...):
  map    balanced prompts (every (a_k, b_k) cell equally often), with the earlier digits tied and with them decided. Flag of the residual stream by layer and
         position, by component; every neuron's share of the flag; for the top neurons the full gate / up / activation tables, how the flag arises inside the
         neuron (from separate digits, or copied from a flag already in the input), and where their a-tuning and b-tuning come from (heads, MLPs, embedding)
  path   pairs of prompts that differ in one digit of a. "local": a_k tied vs not. "prefix": a_(k-1) tied vs not, a_k == b_k in both (the gate).
         Direct path of every head / MLP into MLPs 9, 10, 11 (offline, exact); full patches of heads, attention edges, and of the top-K flag neurons
  use    remove the flag at the TIED digits (b_j, j < k, on prompts first differing at k): sign, whole answer, the verdict at b_k; add it where a place has
         already decided; which heads read it
  match  the heads that look at a_k (or the token after it) only when the digits match: attention by condition, pattern or content, what makes them match,
         behaviour when they are made blind to a match or shown a false one, and whether the same direction fires for repeated letters and words
  ctrl   fairer controls for stage use
  err    greedy answers without the flag: wrong sign, wrong length or wrong digits
  four   the four neurons of MLP 9 that multiply a wave of a_k by the same wave of b_k
Outputs: OUT/eq_<stage>.json. Env as sign_circuit.py (SMOKE, SC_G, SC_TF32, SC_UPLOAD), EQ_M=base,G6,G50.
"""
import sys, os
_av = sys.argv[:]; sys.argv = [_av[0], _av[1]]
from sign_circuit import *
ST = _av[2:] or ["map", "path", "use"]
MODS = [k for k in os.environ.get("EQ_M", "base,G6,G50").split(",") if k == "base" or int(k[1:]) in GS]
LA = 12; NI = model.config.intermediate_size; Ly = model.model.layers; KS = [1, 2, 3, 4]; unit = lambda v: v / v.norm()
I4 = lambda d: int("".join(map(str, d))); PK = lambda k: 10 + k          # position of b_k; a_k sits at 5 + k, the token after it at 6 + k
rand = lambda n, seed: torch.randn(n, 896, device=dev, generator=torch.Generator(device=dev).manual_seed(seed))

# ------------------------------------------------------------------ prompts
def cells(k): lo = 1 if k == 1 else 0; return [(x, y) for x in range(lo, 10) for y in range(lo, 10)]
def dg(rng, i): return rng.randint(1 if i == 0 else 0, 9)
def balanced(k, per, prefix, seed):
    """Every (a_k, b_k) cell `per` times. prefix 'tied': earlier digits equal; 'decided': the digit k-1 differs (digits before it equal)."""
    rng = random.Random(seed); rows = []
    for x, y in cells(k):
        for _ in range(per):
            a = [dg(rng, i) for i in range(4)]; b = [dg(rng, i) for i in range(4)]
            for j in range(k - 1): b[j] = a[j]
            if prefix == "decided":
                while b[k - 2] == a[k - 2]: b[k - 2] = dg(rng, k - 2)
            a[k - 1], b[k - 1] = x, y; rows.append(row(I4(a), I4(b), da=a, db=b))
    return rows
def ids_t(rows): return torch.tensor([r["ids"] for r in rows], device=dev)
def flag_pairs(k, n, kind, seed):
    """(tied, untied) prompts that differ in one digit of a. Marginally a_k and b_k are uniform on both sides."""
    rng = random.Random(seed); P = []
    while len(P) < n:
        a = [dg(rng, i) for i in range(4)]; b = [dg(rng, i) for i in range(4)]
        for j in range(k): b[j] = a[j]
        j = k - 1 if kind == "local" else k - 2; c = a[:]
        while c[j] == a[j]: c[j] = dg(rng, j)
        P.append((row(I4(a), I4(b)), row(I4(c), I4(b))))
    return P

# ------------------------------------------------------------------ forward pass with everything needed at one position
def runx(ids, zp=None, vp=None, block=None, hooks=(), save=False, attn=False, pp=None):
    """hooks: functions that register hooks and return a handle. Returns logits at position 23, hidden states, and (save) head outputs z and values v."""
    if save: C.save_z, C.save_v = {}, {}
    if attn: C.save_attn = {}
    C.patch_z = zp or {}; C.vpatch = vp or {}; C.block = block or {}; C.patch_p = pp or {}; hk = [h() for h in hooks]; Tn = ids.shape[1]
    C.mask = torch.full((Tn, Tn), float("-inf"), device=dev).triu(1)[None, None]
    try: out = model.model(input_ids=ids, output_hidden_states=True)
    finally:
        for h in hk: h.remove()
        C.patch_z = {}; C.vpatch = {}; C.block = {}; C.patch_p = {}
    r = dict(last=out.last_hidden_state, lg=model.lm_head(out.last_hidden_state[:, 23]), hid=out.hidden_states, z=C.save_z, v=C.save_v, attn=C.save_attn); C.save_z = C.save_v = C.save_attn = None
    return r
def neuron_hook(l, pos, idx, src):
    """Set neurons idx of MLP l at pos (int or list) to src [B or 1, (len(pos),) len(idx)]."""
    def reg():
        def f(m, a):
            x = a[0].clone()
            if isinstance(pos, int): x[:, pos, idx] = src
            else:
                for i, p in enumerate(pos): x[:, p, idx] = src[:, i]
            return (x,)
        return Ly[l].mlp.down_proj.register_forward_pre_hook(f)
    return reg
def res_hook(li, f):        # edits the residual stream with hidden index li (output of layer li - 1)
    return lambda: layer_hook(li - 1, f)
def cap_at(ids, p, bs=400):
    """Everything at position p for layers 0..11: h (input of the layer), mid (input of the MLP before its norm), head outputs in z form, MLP output; and h 12..16."""
    out = defaultdict(list)
    for i in range(0, len(ids), bs):
        mo = {}; hk = [(lambda l=l: Ly[l].mlp.register_forward_hook(lambda m, a, o: mo.__setitem__(l, o[:, p].clone()))) for l in range(LA)]
        r = runx(ids[i:i + bs], hooks=hk, save=True)
        out["h"].append(torch.stack([r["hid"][l][:, p] for l in range(17)], 1)); out["z"].append(torch.stack([r["z"][l][:, p] for l in range(LA)], 1)); out["m"].append(torch.stack([mo[l] for l in range(LA)], 1)); out["ld"].append(ld(r["lg"]))
    o = {k: torch.cat(v) for k, v in out.items()}; o["mid"] = torch.stack([o["h"][:, l] + o["z"][:, l] @ Ly[l].self_attn.o_proj.weight.T for l in range(LA)], 1); return o
def mlp_parts(l, mid): x = Ly[l].post_attention_layernorm(mid); m = Ly[l].mlp; g, u = m.gate_proj(x), m.up_proj(x); return g, u, F.silu(g) * u
def head_out(l, h, z): return z[..., HS(h)] @ Ly[l].self_attn.o_proj.weight[:, HS(h)].T

# ------------------------------------------------------------------ cell tables and the flag contrast
def table(X, c, nc): return cellmeans(X.float(), c, nc)[0]
def eqmask(nl): return torch.eye(nl, device=dev).flatten().bool()
def flag(M):          # M [nl*nl, D] cell means
    e = eqmask(int(round(math.sqrt(M.shape[0])))); return M[e].mean(0) - M[~e].mean(0)
def split(M): nl = int(round(math.sqrt(M.shape[0]))); T_ = M.view(nl, nl, -1); g = T_.mean((0, 1)); A = T_.mean(1) - g; B = T_.mean(0) - g; return g, A, B, T_ - g - A[:, None] - B[None]
def additive(M): g, A, B, _ = split(M); return (g + A[:, None] + B[None]).reshape(M.shape)
def auc1(s, y): r = torch.empty_like(s); r[s.argsort()] = torch.arange(1, len(s) + 1, device=dev, dtype=s.dtype); n1 = y.sum(); n0 = len(s) - n1; return ((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0)).item()
def prof(t, k):        # mean of a scalar table by b_k - a_k
    cs = cells(k); d = defaultdict(list)
    for (x, y), v in zip(cs, t.tolist()): d[y - x].append(v)
    return {str(q): R(np.mean(v)) for q, v in sorted(d.items())}
corr = lambda a, b: ((a - a.mean(0)) * (b - b.mean(0))).sum(0) / ((a - a.mean(0)).norm(dim=0) * (b - b.mean(0)).norm(dim=0) + 1e-9)

DIRS = {}          # model -> {"u": {k: [17, 896]}, "step": {k: [896]}, "rank": [(layer, neuron)], "base": {k: {l: untied mean activation by b digit}} ...}
def analyse(key, full=True):
    per = 6 if SMOKE else 40; res = {"k": {}}; D = {"u": {}, "step": {}, "off": {}, "coord": {}, "inter": {}}; share = torch.zeros(4, LA, NI, device=dev); share_d = torch.zeros(4, LA, NI, device=dev); keep = {}
    WD = [Ly[l].mlp.down_proj.weight for l in range(LA)]
    for k in KS:
        nl = 9 if k == 1 else 10; nc = nl * nl; rows = balanced(k, per, "tied", 100 + k); ids = ids_t(rows); lo = 1 if k == 1 else 0
        c = torch.tensor([(r["da"][k - 1] - lo) * nl + r["db"][k - 1] - lo for r in rows], device=dev); half = (torch.arange(len(rows), device=dev) % 2 == 0); tied = eqmask(nl)[c]; p = PK(k)
        S = cap_at(ids, p); H = S["h"]; o = {}
        T1 = torch.stack([table(H[half, l], c[half], nc) for l in range(17)]); T2 = torch.stack([table(H[~half, l], c[~half], nc) for l in range(17)]); Tm = (T1 + T2) / 2
        F1 = torch.stack([flag(t) for t in T1]); F2 = torch.stack([flag(t) for t in T2]); U = F1 / F1.norm(dim=1, keepdim=True); D["u"][k] = U; u = U[12]
        o["flag_norm2_cv"] = TL((F1 * F2).sum(1)); o["flag_along_u12"] = TL(F2 @ u); o["cos_to_u12"] = TL(U @ u); o["auc_heldout"] = [R(auc1(H[~half, l] @ U[l], tied[~half])) for l in range(17)]
        o["resid_norm"] = TL(H.norm(dim=-1).mean(0)); o["profile_h"] = {l: prof(Tm[l] @ U[l] - (Tm[l] @ U[l]).mean(), k) for l in (4, 8, 9, 10, 11, 12, 14, 16)}; t12 = T2[12] @ u; o["table_u12"] = TL(t12 - t12.mean(), 2)
        x_ = torch.tensor([a_ for a_, _ in cells(k)], device=dev); y_ = torch.tensor([b_ for _, b_ in cells(k)], device=dev); D["step"][k] = unit(Tm[12][y_ > x_].mean(0) - Tm[12][y_ < x_].mean(0)); o["cos_step_flag"] = R(D["step"][k] @ u)
        e = eqmask(nl); D["coord"][k] = torch.stack([(Tm[l][~e] @ U[l]).mean() for l in range(17)]); D.setdefault("amt", {})[k] = torch.stack([F2[l] @ U[l] for l in range(17)])
        # is it one direction? the interaction at the ten tied cells, singular values
        I12 = split(Tm[12])[3].reshape(nc, -1)[e]; sv = torch.linalg.svdvals(I12); o["tied_cells_interaction"] = {"sv2_share": TL(sv.pow(2) / sv.pow(2).sum()), "share_along_u": R((I12 @ u).pow(2).sum() / I12.pow(2).sum()), "by_digit_along_u": TL(I12 @ u)}
        # which components write it: contribution to the flag along u12 (sums to flag_along_u12[12])
        comp = {"embed": R(flag(table(H[~half, 0], c[~half], nc)) @ u)}; hd = torch.zeros(LA, NH)
        for l in range(LA):
            comp[f"mlp{l}"] = R(flag(table(S["m"][~half, l], c[~half], nc)) @ u)
            for h in range(NH): hd[l, h] = flag(table(head_out(l, h, S["z"][~half, l]), c[~half], nc)) @ u
        o["comp"] = comp; o["heads"] = TL(hd)
        # neurons
        o["mlp"] = {}
        for l in range(LA):
            g, up, act = mlp_parts(l, S["mid"][:, l]); A1, A2 = table(act[half], c[half], nc), table(act[~half], c[~half], nc); w = WD[l].T @ u; fl = flag(A2); share[k - 1, l] = fl * w; share_d[k - 1, l] = flag(A1) * w
            if l >= 3:
                Gt, Ut, At = table(g, c, nc), table(up, c, nc), (A1 + A2) / 2; D["off"][(k, l)] = torch.stack([At.view(nl, nl, NI)[[i for i in range(nl) if i != y]][:, y].mean(0) for y in range(nl)])          # untied mean by b digit
                Ga, Ua = additive(Gt), additive(Ut); f = lambda A: R(flag(A) @ w); mG, gA, gB, _ = split(Gt); mU, uA, uB, _ = split(Ut); br = lambda m_, a_, b_: (m_ + a_[:, None] + b_[None]).reshape(nc, -1); z_ = torch.zeros_like(gA)
                o["mlp"][l] = {"true": f(At), "from_cell_mean_gate_up": f(F.silu(Gt) * Ut), "separate digits only": f(F.silu(Ga) * Ua), "separate, gate only (up constant)": f(F.silu(Ga) * mU), "gate has a, up has b": f(F.silu(br(mG, gA, z_)) * br(mU, z_, uB)),
                               "gate has b, up has a": f(F.silu(br(mG, z_, gB)) * br(mU, uA, z_)), "separate digits, gate signal only a & up only a": f(F.silu(br(mG, gA, z_)) * br(mU, uA, z_))}
                Xad = additive(table(Ly[l].post_attention_layernorm(S["mid"][:, l]), c, nc)); m = Ly[l].mlp; o["mlp"][l]["whole MLP on additive cell-mean input"] = f(F.silu(m.gate_proj(Xad)) * m.up_proj(Xad))
                D.setdefault("dact", {})[(k, l)] = flag(At)
                D["inter"][(k, l)] = split(table(S["m"][:, l], c, nc))[3].reshape(nc, -1)
                keep[(k, l)] = (Gt, Ut, At)
        if full: o["S"] = S; o["c"] = c
        # flag at the other positions: does it travel? (later b digits, end of the question, answer position), and its strength when the prefix is decided
        o["elsewhere"] = {}
        for q in [x for x in range(6, 24) if x >= p and full]:
            X = torch.cat([torch.stack([h[:, q] for h in runx(ids[i:i + 400])["hid"][:24]], 1)[:, ::1] for i in range(0, len(ids), 400)]) if q in (p, 12, 13, 14, 15, 23) else None
            if X is None: continue
            o["elsewhere"][q] = [R((flag(table(X[half, l], c[half], nc)) * flag(table(X[~half, l], c[~half], nc))).sum()) for l in range(24)]; del X
        if k > 1 and full:
            rd = balanced(k, max(per // 2, 4), "decided", 200 + k); cd = torch.tensor([(r["da"][k - 1] - lo) * nl + r["db"][k - 1] - lo for r in rd], device=dev); Sd = cap_at(ids_t(rd), p)
            o["decided"] = {"flag_along_u": [R(flag(table(Sd["h"][:, l], cd, nc)) @ U[l]) for l in range(17)], "comp": {f"mlp{l}": R(flag(table(Sd["m"][:, l], cd, nc)) @ u) for l in range(LA)}, "S": Sd if full else None, "c": cd}
        res["k"][k] = o; log(f"map {key} k={k}: flag by layer {o['flag_along_u12']} AUC {o['auc_heldout'][4:13]} | MLP parts {[(l, o['comp'][f'mlp{l}']) for l in (3, 7, 8, 9, 10, 11)]} | decided {o.get('decided', {}).get('flag_along_u', [0] * 13)[12]}")
    tot = torch.stack([torch.tensor(res["k"][k]["flag_along_u12"][12], device=dev) for k in KS]); sh = share / tot[:, None, None]; res["neuron_total_share"] = TL(sh.sum(-1))
    sel_ = (share_d / tot[:, None, None]).mean(0); order = sel_.flatten().argsort(descending=True)          # ranked on half 1, reported on half 2
    D["rank"] = [(int(i) // NI, int(i) % NI) for i in order[:3000]]; cum = torch.stack([sh[i].flatten()[order].cumsum(0) for i in range(4)])
    res["cum_share"] = {n: TL(cum[:, n - 1]) for n in (1, 3, 10, 30, 100, 300, 1000, 3000)}; res["neg_share"] = TL(torch.stack([sh[i][sh[i] < 0].sum() for i in range(4)]))
    res["rank_by_k_overlap"] = {f"top100 k={i + 1} vs k={j + 1}": len(set(share_d[i].flatten().topk(100).indices.tolist()) & set(share_d[j].flatten().topk(100).indices.tolist())) for i in range(4) for j in range(i)}
    res["dir_cos"] = TL(torch.stack([D["u"][k][12] for k in KS]) @ torch.stack([D["u"][k][12] for k in KS]).T)
    fnw = model.model.norm.weight; ub = unit(sum(D["u"][k][12] for k in KS)); ln = (ub * fnw) @ model.lm_head.weight.T; res["lens"] = [[tok.decode([t]) for t in ln.topk(12).indices.tolist()], [tok.decode([t]) for t in (-ln).topk(12).indices.tolist()]]
    DIRS[key] = D
    return res, D, sh, keep

def sparse_probe(r, D):
    """Predictor and analyse: an L1 logistic classifier of "a_k == b_k" on the activations of MLPs 9-11 (all four places together). Does it pick the neurons that write the flag?"""
    X = torch.cat([torch.cat([mlp_parts(l, r["k"][k]["S"]["mid"][:, l])[2] for l in (9, 10, 11)], 1) for k in KS]); y = torch.cat([eqmask(9 if k == 1 else 10)[r["k"][k]["c"]] for k in KS]).float()
    tr = torch.arange(len(y), device=dev) % 2 == 0; mu, sd = X[tr].mean(0), X[tr].std(0) + 1e-6; X = (X - mu) / sd; wt = torch.where(y > 0, 0.5 / y[tr].mean(), 0.5 / (1 - y[tr].mean())); out = {}; Xt, yt, wT = X[tr], y[tr], wt[tr]
    v = torch.randn(X.shape[1], device=dev)
    for _ in range(20): v = unit(Xt.T @ (Xt @ v))
    lr = 4 / ((Xt @ v).pow(2).sum() / len(yt) * wT.max()); rank = [t for t in D["rank"] if t[0] >= 9]
    for lam in (0.1, 0.03, 0.01, 0.003):
        w = torch.zeros(X.shape[1], device=dev); b = torch.zeros((), device=dev); z, w0, t0 = w.clone(), w.clone(), 1.0
        for _ in range(600):          # FISTA
            g = wT * (torch.sigmoid(Xt @ z + b) - yt) / len(yt); w = F.softshrink(z - lr * (Xt.T @ g), float(lr * lam)); b = b - g.sum(); t1 = (1 + math.sqrt(1 + 4 * t0 * t0)) / 2; z = w + (t0 - 1) / t1 * (w - w0); w0, t0 = w, t1
        nz = w.abs().argsort(descending=True)[: int((w != 0).sum())].tolist(); picked = [(9 + i // NI, i % NI) for i in nz]
        out[lam] = {"neurons used": len(nz), "AUC held out": R(auc1(X[~tr] @ w, y[~tr] > 0), 4), "by layer 9, 10, 11": [sum(l == q for l, _ in picked) for q in (9, 10, 11)], "of its neurons in the flag writers' top 100, 300, 1000": [len(set(picked) & set(rank[:K])) for K in (100, 300, 1000)], "largest": [(l, n, R(w[(l - 9) * NI + n])) for l, n in picked[:12]]}
    return out

def stage_map():
    res = {"models": {}}
    for key in MODS:
        set_model(key); r, D, sh, keep = analyse(key); WU = model.lm_head.weight; fnw = model.model.norm.weight; r["top"] = []; r["sparse_probe"] = sparse_probe(r, D); log(f"map {key}: sparse probe {r['sparse_probe']}")
        for rk, (l, n) in enumerate(D["rank"][:60]):
            t = {"l": l, "n": n, "share": TL(sh[:, l, n], 4), "w_sign": int(torch.sign(Ly[l].mlp.down_proj.weight[:, n] @ D["u"][3][12])), "k": {}}; wd = Ly[l].mlp.down_proj.weight[:, n]; lens = (wd * fnw) @ WU.T
            t["cos_down_u"] = [R(F.cosine_similarity(wd, D["u"][k][12], dim=0)) for k in KS]; t["lens"] = [[tok.decode([q]) for q in lens.topk(5).indices.tolist()], [tok.decode([q]) for q in (-lens).topk(5).indices.tolist()]]
            if l >= 3:
                for k in KS:
                    Gt, Ut, At = (x[:, n:n + 1] for x in keep[(k, l)]); wn = 1.0; mG, gA, gB, _ = split(Gt); mU, uA, uB, _ = split(Ut); full = flag(At).item() + 1e-9
                    q = {"g0": R(mG[0]), "u0": R(mU[0]), "gA": TL(gA[:, 0], 2), "gB": TL(gB[:, 0], 2), "uA": TL(uA[:, 0], 2), "uB": TL(uB[:, 0], 2), "corr gA gB": R(corr(gA, gB)[0]), "corr uA uB": R(corr(uA, uB)[0]), "corr gA uB": R(corr(gA, uB)[0]), "corr uA gB": R(corr(uA, gB)[0]),
                         "flag_act": R(full), "additive_share": R(flag(F.silu(additive(Gt)) * additive(Ut)).item() / full), "gate_only_share": R(flag(F.silu(additive(Gt)) * mU).item() / full)}
                    if k in (2, 3) or rk < 20: q["act"] = TL(At[:, 0], 2)
                    t["k"][k] = q
            r["top"].append(t)
        # population: tuning match between the a side and the b side, weighted by each neuron's share of the flag
        r["tuning"] = {}
        for l in (9, 10, 11):
            for k in KS:
                Gt, Ut, At = keep[(k, l)]; mG, gA, gB, _ = split(Gt); mU, uA, uB, _ = split(Ut); w = sh[k - 1, l].clamp(min=0); tp = w.topk(100).indices; W_ = w[tp] / w[tp].sum(); nl = gA.shape[0]
                q = {nm: R((corr(a_, b_)[tp] * W_).sum()) for nm, a_, b_ in (("gA gB", gA, gB), ("uA uB", uA, uB), ("gA uB", gA, uB), ("uA gB", uA, gB))}; q["all neurons gA gB"] = R(corr(gA, gB).mean())
                q["share of top 100 whose activation peaks on a tied cell"] = R(eqmask(nl)[(At * torch.sign(Ly[l].mlp.down_proj.weight.T @ D["u"][k][12]))[:, tp].argmax(0)].float().mean())
                bestd = At[eqmask(nl)][:, tp] * torch.sign((Ly[l].mlp.down_proj.weight.T @ D["u"][k][12])[tp]); q["preferred tied digit histogram"] = torch.bincount(bestd.argmax(0), minlength=nl).tolist()
                if nl == 10: q["a-tuning Fourier power 1..5"] = TL((torch.fft.rfft(gA[:, tp], dim=0).abs().pow(2)[1:6] * W_).sum(1) / (torch.fft.rfft(gA[:, tp], dim=0).abs().pow(2)[1:6] * W_).sum())
                r["tuning"][f"{l},{k}"] = q
        # where the a-tuning and the b-tuning of the flag neurons come from: every component's share of the variance of gA, gB, uA, uB over digits (linear given the norm's scale)
        r["source"] = {}
        for l in (9, 10, 11):
            for k in KS:
                S, c = r["k"][k]["S"], r["k"][k]["c"]; nl = 9 if k == 1 else 10; w = sh[k - 1, l].clamp(min=0); tp = w.topk(100).indices; m = Ly[l].mlp; W_ = w[tp] / w[tp].sum()
                nrm = Ly[l].post_attention_layernorm; scale = nrm.weight / torch.sqrt(S["mid"][:, l].pow(2).mean(-1, keepdim=True) + nrm.variance_epsilon)
                comps = [("embed", S["h"][:, 0])] + [(f"mlp{j}", S["m"][:, j]) for j in range(l)] + [(f"{j}.{h}", head_out(j, h, S["z"][:, j])) for j in range(l + 1) for h in range(NH)]; out = {}
                for nm, WW in (("gate", m.gate_proj.weight[tp]), ("up", m.up_proj.weight[tp])):
                    _, tA, tB, tI = split(table((S["mid"][:, l] * scale) @ WW.T, c, nl * nl)); lst = {"a": [], "b": [], "inter": []}
                    for cn, X in comps:
                        _, cA, cB, cI = split(table((X * scale) @ WW.T, c, nl * nl))
                        for q, x1, x2 in (("a", cA, tA), ("b", cB, tB), ("inter", cI.reshape(-1, 100), tI.reshape(-1, 100))): lst[q].append((R(((x1 * x2).sum(0) / x2.pow(2).sum(0) * W_).sum()), cn))
                    out[nm] = {q: sorted(v, key=lambda t: -abs(t[0]))[:10] for q, v in lst.items()}; out[nm]["size a, b, inter"] = [R(((t.pow(2).reshape(-1, 100).mean(0)).sqrt() * W_).sum()) for t in (tA, tB, tI)]
                    if k > 1:          # the same tuning when the prefix is decided
                        Sd, cd = r["k"][k]["decided"]["S"], r["k"][k]["decided"]["c"]; sd = nrm.weight / torch.sqrt(Sd["mid"][:, l].pow(2).mean(-1, keepdim=True) + nrm.variance_epsilon); g0, dA, dB, dI = split(table((Sd["mid"][:, l] * sd) @ WW.T, cd, nl * nl)); t0 = split(table((S["mid"][:, l] * scale) @ WW.T, c, nl * nl))[0]
                        out[nm]["decided: size a, b, inter"] = [R(((t.pow(2).reshape(-1, 100).mean(0)).sqrt() * W_).sum()) for t in (dA, dB, dI)]; out[nm]["decided: slope of a-tuning, b-tuning on the tied-prefix one"] = [R(((x1 * x2).sum(0) / x2.pow(2).sum(0) * W_).sum()) for x1, x2 in ((dA, tA), (dB, tB))]
                        out[nm]["mean level: tied prefix, decided prefix"] = [R((t0 * W_).sum()), R((g0 * W_).sum())]
                r["source"][f"{l},{k}"] = out
        for k in KS:
            for q in ("S", "c"): r["k"][k].pop(q)
            if "decided" in r["k"][k]: r["k"][k]["decided"].pop("S"); r["k"][k]["decided"].pop("c")
        res["models"][key] = r; log(f"map {key}: cumulative share of the top neurons {r['cum_share']}; top ten {[(t['l'], t['n'], t['share']) for t in r['top'][:10]]}"); keep.clear(); torch.cuda.empty_cache(); dump("eq_map", res)
    ks = list(DIRS); res["rank_overlap_models"] = {f"{a} vs {b} top {n}": len(set(DIRS[a]["rank"][:n]) & set(DIRS[b]["rank"][:n])) for i, a in enumerate(ks) for b in ks[:i] for n in (30, 100, 300)}; dump("eq_map", res)

def dirs(key):
    set_model(key)
    if key not in DIRS: analyse(key, full=False); torch.cuda.empty_cache()
    return DIRS[key]

def stage_path():
    res = {"models": {}}; n = 40 if SMOKE else 400
    for key in ([m for m in MODS if m != "G50"] or MODS):
        D = dirs(key); r = {}
        for kind in ("local", "prefix"):
            for k in KS if kind == "local" else KS[1:]:
                P = flag_pairs(k, n, kind, 300 + k); it, iu = ids_of(P, 0), ids_of(P, 1); p = PK(k); St, Su = cap_at(it, p), cap_at(iu, p); u = D["u"][k][12]; o = {}; rt, ru = runx(it, save=True, attn=True), runx(iu, save=True, attn=True)
                fl = lambda hid: (hid[12][:, p] @ u); ft, fu = fl(rt["hid"]), fl(ru["hid"]); gap = (ft - fu).mean(); o["gap"] = R(gap); o["gap_by_layer"] = [R(((St["h"][:, l] - Su["h"][:, l]) @ D["u"][k][l]).mean()) for l in range(17)]
                o["auc"] = R(auc1(torch.cat([ft, fu]), torch.cat([torch.ones(n), torch.zeros(n)]).to(dev).bool()))
                to_t = lambda q: R(((fl(q["hid"]) - fu).mean() / gap)); to_u = lambda q: R(((ft - fl(q["hid"])).mean() / gap))          # share of the flag created in the untied prompt / removed from the tied one
                # (1) direct paths into MLP l: swap one component of its input, keep everything else (no forward pass needed)
                o["direct"] = {}
                for l in (9, 10, 11):
                    w = Ly[l].mlp.down_proj.weight.T @ u; F_ = lambda mid: (mlp_parts(l, mid)[2] @ w).mean(); mt, mu = St["mid"][:, l], Su["mid"][:, l]; a1, a0 = F_(mt), F_(mu); g_ = a1 - a0
                    comps = [(f"mlp{j}", St["m"][:, j] - Su["m"][:, j]) for j in range(l)] + [(f"{j}.{h}", head_out(j, h, St["z"][:, j] - Su["z"][:, j])) for j in range(l + 1) for h in range(NH)]; dd = dict(comps); lst = [(R((F_(mu + d) - a0) / g_), R((a1 - F_(mt - d)) / g_), cn) for cn, d in comps]
                    grp = {"all heads 8-11": [c for c in dd if "." in c and int(c.split(".")[0]) >= 8], "all heads 0-7": [c for c in dd if "." in c and int(c.split(".")[0]) < 8], "MLPs 0-7": [f"mlp{j}" for j in range(8)], "MLPs 8-10": [f"mlp{j}" for j in range(8, l)], "9.11": ["9.11"], "9.11 + 10.2": [c for c in ("9.11", "10.2") if c in dd],
                           "9.10 + 9.11 + 9.13": ["9.10", "9.11", "9.13"], "9.10 + 9.11 + 9.13 + 10.2": [c for c in ("9.10", "9.11", "9.13", "10.2") if c in dd], "3.4 + mlp3": ["3.4", "mlp3"], "everything": list(dd)}
                    o["direct"][l] = {"flag written, tied and untied": [R(a1), R(a0)], "share_of_gap": R(g_ / gap), "top": sorted(lst, key=lambda t: -(abs(t[0]) + abs(t[1])))[:14],
                                      "groups [creates, removes]": {gn: [R((F_(mu + sum(dd[c] for c in cs)) - a0) / g_), R((a1 - F_(mt - sum(dd[c] for c in cs))) / g_)] for gn, cs in grp.items() if cs}}
                # (2) full patches at b_k: head outputs, MLP outputs, attention edges
                Hd = torch.zeros(LA, NH, 2)
                for l in range(LA):
                    for h in range(NH): Hd[l, h, 0] = to_t(runx(iu, zp={l: [(HS(h), p, rt["z"][l])]})); Hd[l, h, 1] = to_u(runx(it, zp={l: [(HS(h), p, ru["z"][l])]}))
                o["head"] = TL(Hd)
                def mo_hook(l, src): return lambda: Ly[l].mlp.register_forward_hook(lambda m, a, q: (lambda y: (y.__setitem__((slice(None), p), src), y)[1])(q.clone()))
                o["mlp"] = {l: [to_t(runx(iu, hooks=[mo_hook(l, St["m"][:, l])])), to_u(runx(it, hooks=[mo_hook(l, Su["m"][:, l])]))] for l in range(LA)}
                j = k if kind == "local" else k - 1; pa, pn, AO, Bs = 5 + j, 6 + j, [6, 7, 8, 9, 10], [11, 12, 13, 14]; VP = lambda dst, src, c, ls=range(NL), hs=slice(0, NH): {l: [(hs, dst, src, c["v"][l])] for l in ls}
                ve = lambda dst, src, **kw: [to_t(runx(iu, vp=VP(dst, src, rt, **kw))), to_u(runx(it, vp=VP(dst, src, ru, **kw)))]; ob = [q for q in Bs if q < p]
                o["edges"] = {"b_k reads the changed digit": ve([p], [pa]), "b_k reads the token after it": ve([p], [pn]), "b_k reads the token after it, head 9.11 only": ve([p], [pn], ls=[9], hs=slice(11, 12)), "b_k reads any a digit / op": ve([p], AO), "earlier b digits read a / op": ve(ob, AO) if ob else None,
                              "b_k reads the token before it (b_(k-1) or op)": ve([p], [p - 1]), "b_k reads the token before it, head 10.2 only": ve([p], [p - 1], ls=[10], hs=slice(2, 3)), "b_k reads any earlier b digit": ve([p], ob) if ob else None, "the token after reads the changed digit": ve([pn], [pa]), "same, head 8.7 only": ve([pn], [pa], ls=[8], hs=slice(7, 8)),
                              "b digits read a / op, layers 0-7": ve(Bs, AO, ls=range(8)), "b digits read a / op, layers 8-11": ve(Bs, AO, ls=range(8, 12)), "b digits read a / op, all layers": ve(Bs, AO)}
                o["attn_tied_minus_untied"] = sorted([(R((rt["attn"][l][:, h, p - C.attn_from, s_] - ru["attn"][l][:, h, p - C.attn_from, s_]).mean()), f"{l}.{h}", s_) for l in range(LA) for h in range(NH) for s_ in range(6, p + 1)], key=lambda t: -abs(t[0]))[:14]
                o["attn_9_11_10_2"] = {f"{l}.{h}": [TL(q["attn"][l][:, h, p - C.attn_from, 6:15].mean(0), 2) for q in (rt, ru)] for l, h in ((3, 4), (9, 11), (9, 13), (9, 10), (10, 2), (11, 10), (11, 12))}
                # (3) neurons: swap the top-K flag neurons (one list for all places, ranked on other prompts) between the two prompts at b_k
                At, Au = [mlp_parts(l, St["mid"][:, l])[2] for l in range(LA)], [mlp_parts(l, Su["mid"][:, l])[2] for l in range(LA)]; o["neurons"] = {}; rg = random.Random(5); Tk = lambda lst: {l: torch.tensor([n_ for l_, n_ in lst if l_ == l], device=dev) for l in range(LA) if any(l_ == l for l_, _ in lst)}
                rank911 = [t for t in D["rank"] if t[0] in (9, 10, 11)]; sets = {f"top {K}": D["rank"][:K] for K in (1, 3, 10, 30, 100, 300, 1000)}; sets.update({f"random {K}": [(l_, rg.randrange(NI)) for l_, _ in D["rank"][:K]] for K in (100, 1000)}); sets.update({f"top {K} in MLPs 9-11": rank911[:K] for K in (30, 100, 300)}); sets.update({f"MLP {l}, all": [(l, i) for i in range(NI)] for l in (9, 10, 11)}); sets["MLPs 9-11, all"] = [(l, i) for l in (9, 10, 11) for i in range(NI)]
                for nm, lst in sets.items():
                    td = Tk(lst); qt = runx(iu, hooks=[neuron_hook(l, p, ix, At[l][:, ix]) for l, ix in td.items()]); qu = runx(it, hooks=[neuron_hook(l, p, ix, Au[l][:, ix]) for l, ix in td.items()])
                    o["neurons"][nm] = [to_t(qt), to_u(qu)]
                    if nm.startswith("top"):          # AUC of the summed activation x write weight of only these neurons
                        s_ = lambda A: sum((A[l][:, ix] * (Ly[l].mlp.down_proj.weight[:, ix].T @ u)).sum(1) for l, ix in td.items()); o["neurons"][nm].append(R(auc1(torch.cat([s_(At), s_(Au)]), torch.cat([torch.ones(n), torch.zeros(n)]).to(dev).bool())))
                # (4) does the weak early flag matter? remove it (its own direction, at every hidden index 4..9) and see what is left at h12
                if kind == "local":
                    U = D["u"][k]; cm = D["coord"][k]
                    def ab(li):
                        def f(h): h = h.clone(); h[:, p] -= ((h[:, p] @ U[li]) - cm[li])[:, None] * U[li]; return h
                        return f
                    q1, q2 = (runx(x, hooks=[res_hook(li, ab(li)) for li in range(4, 10)]) for x in (it, iu)); o["early flag removed at h4..h9: share of the flag left at h12"] = R((fl(q1["hid"]) - fl(q2["hid"])).mean() / gap)
                r[f"{kind} {k}"] = o; log(f"path {key} {kind} k={k}: gap {o['gap']} AUC {o['auc']} | direct MLP9 {o['direct'][9]['top'][:4]} MLP10 {o['direct'][10]['top'][:4]} MLP11 {o['direct'][11]['top'][:4]} | neurons {o['neurons']} | edges {o['edges']}")
                res["models"][key] = r; del rt, ru, St, Su, At, Au; torch.cuda.empty_cache()
            dump("eq_path", res)

# ------------------------------------------------------------------ who uses the flag
def with_answers(rows):
    """ids padded on the right with the answer (attention is causal, so position 23 is untouched), plus the mask of positions that predict answer tokens and the end."""
    A = [T(str(r["a"] - r["b"] if r["op"] == "-" else r["a"] + r["b"])) for r in rows]; m = max(map(len, A)); N = len(rows); ids = torch.full((N, 24 + m), tok.pad_token_id, device=dev); tgt = torch.full((N, m + 1), -1, device=dev)
    for i, (r, a) in enumerate(zip(rows, A)): ids[i, :24] = torch.tensor(r["ids"]); ids[i, 24:24 + len(a)] = torch.tensor(a); tgt[i, :len(a)] = torch.tensor(a); tgt[i, len(a)] = -2
    return ids, tgt
isdig = torch.zeros(model.lm_head.weight.shape[0], dtype=torch.bool, device=dev); isdig[DIG] = True
def ans_ok(last, tgt):
    pr = (last[:, 23:23 + tgt.shape[1]] @ model.lm_head.weight.T).argmax(-1); ok = torch.where(tgt >= 0, pr == tgt, torch.where(tgt == -2, ~isdig[pr], torch.ones_like(pr, dtype=torch.bool))); return ok.all(1)
def strat(k, n, seed, eq=False):
    """First differing digit k (or a == b); signs balanced. Later digits random."""
    rng = random.Random(seed); rows = []
    while len(rows) < n:
        a = [dg(rng, i) for i in range(4)]; b = a[:k - 1] + [dg(rng, i) for i in range(k - 1, 4)] if not eq else a[:]
        if not eq and (a[k - 1] == b[k - 1] or (a[k - 1] < b[k - 1]) != (len(rows) % 2 == 0)): continue
        rows.append(row(I4(a), I4(b), da=a, db=b))
    return rows
def measure(D, rows, hooks, kk=None, zp=None, save=False, pp=None):
    ids, tgt = with_answers(rows); q = runx(ids, hooks=hooks, zp=zp, save=save, attn=True, pp=pp); L = ld(q["lg"]); neg = torch.tensor([x["neg"] for x in rows], device=dev).bool(); m = q["lg"].argmax(-1) == MINUS; o = {"answer": R(ans_ok(q["last"], tgt).float().mean())}
    if neg.any(): o.update(ld_neg=R(L[neg].mean()), ld_pos=R(L[~neg].mean()), minus_neg=R(m[neg].float().mean()), minus_pos=R(m[~neg].float().mean()))
    else: o.update(ld=R(L.mean()), first_is_0=R((q["lg"].argmax(-1) == DIG[0]).float().mean()), minus=R(m.float().mean()))
    if kk:
        s = q["hid"][12][:, PK(kk)] @ D["step"][kk]; da, db = (torch.tensor([x[f] for x in rows], device=dev) for f in ("da", "db")); up, dn = db[:, kk - 1] > da[:, kk - 1], db[:, kk - 1] < da[:, kk - 1]; o["verdict_gap_at_bk"] = R(s[up].mean() - s[dn].mean()); o["attn 12.8 b4 -> b1..b4"] = TL(q["attn"][12][:, 8, 14 - C.attn_from, 11:15].mean(0), 2)
    return o, q
def kv_hooks(D, l, which, places):
    U_ = {j: D["u"][j][min(l, 16)] for j in places}; c_ = {j: D["coord"][j][min(l, 16)] for j in places}; raw = {}
    def grab(m, a): raw["x"] = a[0]
    def f(m, a):
        x = raw["x"].clone()
        for j in places: q = x[:, PK(j)]; x[:, PK(j)] = q + (c_[j] - q @ U_[j])[:, None] * U_[j]
        return (Ly[l].input_layernorm.__class__.forward(Ly[l].input_layernorm, x),)
    return [lambda: Ly[l].input_layernorm.register_forward_pre_hook(grab)] + [(lambda w=w: getattr(Ly[l].self_attn, w + "_proj").register_forward_pre_hook(f)) for w in which]
def stage_use():
    res = {"models": {}}; n = 60 if SMOKE else 1000
    for key in MODS:
        D = dirs(key); r = {}; lo = lambda j: 1 if j == 1 else 0; rg = random.Random(9); rk = [t for t in D["rank"] if t[0] >= 8]
        nsets = {"flag neurons, top 30": rk[:30], "flag neurons, top 100": rk[:100], "flag neurons, top 300": rk[:300], "random 300": [(l_, rg.randrange(NI)) for l_, _ in rk[:300]]}
        def neu(lst, places, db):          # neurons at tied places -> their untied average for the same b digit
            hk = []
            for l in range(8, LA):
                ix = [m for l_, m in lst if l_ == l]
                if not ix: continue
                ix = torch.tensor(ix, device=dev); src = torch.stack([D["off"][(j, l)][db[:, j - 1] - lo(j)][:, ix] for j in places], 1); hk.append(neuron_hook(l, [PK(j) for j in places], ix, src))
            return hk
        def dirhooks(lis, places, amount=None, vec=None):          # amount None: set the flag coordinate to its untied mean; else add amount x the flag's size
            def mk(li):
                def f(h):
                    h = h.clone()
                    for j in places:
                        v = D["u"][j][li] if vec is None else vec[j]; x = h[:, PK(j)]
                        h[:, PK(j)] = x + ((D["coord"][j][li] - x @ v)[:, None] * v if amount is None else amount * D["amt"][j][li] * v)
                    return h
                return f
            return [res_hook(li, mk(li)) for li in lis]
        def randhooks(lis, places, X):          # the same size of change as removing the flag, along a random direction
            R_ = {j: unit(rand(1, 70 + j)[0]) for j in places}
            def mk(li):
                def f(h):
                    h = h.clone()
                    for j in places: h[:, PK(j)] -= D["amt"][j][li] * R_[j]
                    return h
                return f
            return [res_hook(li, mk(li)) for li in lis]
        def inter(places, da, db):          # everything MLPs 9-11 write there that depends on both digits jointly
            hk = []
            for l in (9, 10, 11):
                def reg(l=l):
                    def f(m, a, o):
                        o = o.clone()
                        for j in places: nl = 10 - lo(j); o[:, PK(j)] -= D["inter"][(j, l)][(da[:, j - 1] - lo(j)) * nl + db[:, j - 1] - lo(j)]
                        return o
                    return Ly[l].mlp.register_forward_hook(f)
                hk.append(reg)
            return hk
        for k in (2, 3, 4, 5):          # 5: a == b
            rows = strat(k, n, 400 + k, eq=k == 5); pl = list(range(1, min(k, 5))); da, db = (torch.tensor([x[f] for x in rows], device=dev) for f in ("da", "db")); kk = k if k < 5 else None; o = {}
            C_ = {"none": [], "flag direction removed after layers 9, 10, 11": dirhooks((10, 11, 12), pl), "flag direction removed after layers 9 .. 15": dirhooks(range(10, 17), pl), "flag direction removed after layer 11 only": dirhooks((12,), pl), "random direction, same size, after layers 9-11": randhooks((10, 11, 12), pl, None),
                  **{nm: neu(lst, pl, db) for nm, lst in nsets.items()}, "all joint (a_j, b_j) output of MLPs 9-11 removed": inter(pl, da, db)}
            for nm, hk in C_.items(): o[nm] = measure(D, rows, hk, kk)[0]
            r[f"stratum {k}"] = o; log(f"use {key} stratum {k}: " + " | ".join(f"{nm}: {v}" for nm, v in o.items()))
        # the flag forged at a place that has already decided (k-1 differs), does the later place speak up?
        for k in (3, 4):
            rng = random.Random(500 + k); rows = strat(k - 1, 2 * n, 500 + k); rows = [x for x in rows if x["da"][k - 1] != x["db"][k - 1]]; j = k - 1; o = {}
            tr = strat(k, n, 400 + k); o["reference: prefix really tied"] = measure(D, tr, [], k)[0]
            for nm, hk in {"none": [], "flag added at b_(k-1), 1x": dirhooks((10,), [j], 1.0), "flag added, 2x": dirhooks((10,), [j], 2.0), "random direction, 2x": dirhooks((10,), [j], 2.0, vec={j: unit(rand(1, 90)[0])})}.items(): o[nm] = measure(D, rows, hk, k)[0]
            r[f"forged, decided at {j}, verdict read at {k}"] = o; log(f"use {key} forged {k}: {o}")
        # a tied digit in the middle, after the sign is already decided (answer digit 0 or 9): does the flag matter there?
        rng = random.Random(600); rows = []
        while len(rows) < n:
            a = [dg(rng, i) for i in range(4)]; b = [dg(rng, i) for i in range(4)]; b[2] = a[2]
            if a[0] != b[0]: rows.append(row(I4(a), I4(b), da=a, db=b))
        da, db = (torch.tensor([x[f] for x in rows], device=dev) for f in ("da", "db"))
        r["tied middle digit, sign already decided"] = {nm: measure(D, rows, hk)[0] for nm, hk in {"none": [], "flag direction removed after layers 9 .. 15": dirhooks(range(10, 17), [3]), "flag neurons, top 300": neu(nsets["flag neurons, top 300"], [3], db)}.items()}; log(f"use {key} middle: {r['tied middle digit, sign already decided']}")
        # which heads read it, and as a key (where to look) or as a value (what to copy)? The flag is taken out of the input of one layer's k_proj / v_proj only, at the tied places
        r["readers"] = {}
        for k in (2, 3, 4):
            rows = strat(k, max(n // 2, 40), 700 + k); pl = list(range(1, k)); f = lambda q: [R(q["answer"]), R(q["ld_neg"] - q["ld_pos"]), R(q["verdict_gap_at_bk"]), R(q["minus_neg"]), R(q["minus_pos"])]; tw = lambda q: q["attn 12.8 b4 -> b1..b4"]
            q0, _ = measure(D, rows, [], k); qa, _ = measure(D, rows, dirhooks(range(10, 17), pl), k); o = {"cols": "answer, LD gap, verdict gap at b_k, '-' on neg, '-' on pos", "none": f(q0), "ablated": f(qa), "layer": {}, "head": {}, "attn 12.8": {"none": tw(q0), "keys of layer 12 only": None}}
            for l in range(10, 22):
                for w in ("k", "v"): q_, _ = measure(D, rows, kv_hooks(D, l, w, pl), k); o["layer"][f"{l} {w}"] = f(q_); (o["attn 12.8"].__setitem__("keys of layer 12 only", tw(q_)) if (l, w) == (12, "k") else None)
            for nm, ls in (("layers 10-11", (10, 11)), ("layers 12-13", (12, 13)), ("layers 14-21", range(14, 22)), ("layers 10-21", range(10, 22))):
                for w in ("k", "v", "kv"): o["layer"][f"{nm} {w}"] = f(measure(D, rows, [h for l in ls for h in kv_hooks(D, l, w, pl)], k)[0])
            dev_ = lambda v: sum(abs(v[i] - o["none"][i]) / (abs(o["none"][i]) + 1e-6) for i in range(3)); tl = sorted([(l, w) for l in range(10, 22) for w in ("k", "v")], key=lambda t: -dev_(o["layer"][f"{t[0]} {t[1]}"]))[:4]
            if (12, "k") not in tl: tl.append((12, "k"))
            for l, w in tl:
                zA = measure(D, rows, kv_hooks(D, l, w, pl), k, save=True)[1]["z"][l]
                for h in range(NH): o["head"][f"{l}.{h} {w}"] = f(measure(D, rows, [], k, zp={l: [(HS(h), None, zA)]})[0])
            r["readers"][k] = o; log(f"use {key} readers {k}: none {o['none']} ablated {o['ablated']} attn {o['attn 12.8']} by layer {o['layer']} heads {sorted(((v, h) for h, v in o['head'].items()), key=lambda t: -dev_(t[0]))[:6]}")
        res["models"][key] = r; dump("eq_use", res)

# ------------------------------------------------------------------ is the flag a "seen this before" match made by attention?
MH = [(2, 2), (3, 0), (3, 4), (7, 7), (7, 11), (9, 10), (9, 13), (11, 10), (11, 12)]; MSRC = {t: (0 if t[0] < 8 else 1) for t in MH}          # these heads look at a_k itself (0) or at the token after it (1)
MSETS = {"9.10": [(9, 10)], "9.10 9.13": [(9, 10), (9, 13)], "11.10 11.12": [(11, 10), (11, 12)], "9.10 9.13 11.10 11.12": MH[5:], "early: 2.2 3.0 3.4 7.7 7.11": MH[:5], "all nine matching heads": MH, "nine other heads of the same layers": [(2, 5), (3, 7), (3, 9), (7, 2), (7, 5), (9, 3), (9, 6), (11, 3), (11, 6)]}
def stage_match():
    res = {"models": {}}; n = 40 if SMOKE else 400; AP = lambda q, l, h, d, s_: q["attn"][l][:, h, d - C.attn_from, s_]
    for key in ([m for m in MODS if m != "G50"] or MODS):
        D = dirs(key); r = {"conditions": {}, "pattern": {}, "sides": {}, "behaviour": {}, "forge": {}, "general": {}}
        # A. attention of the matching heads by condition; digits of a are all different here, so each digit of b matches at most one place
        for k in (2, 3, 4):
            rng = random.Random(800 + k); conds = {c: [] for c in ("tied, prefix tied", "a_k differs, prefix tied", "tied, digit k-1 differs", "tied, no other digit equal", "nothing equal", "b_k equals another digit of a, prefix tied", "b is a shifted by one place")}
            while len(conds["nothing equal"]) < n:
                a = rng.sample(range(1, 10), 4); other = [d for d in range(1, 10) if d not in a]; x = lambda: rng.choice(other); pre = a[:k - 1]; tail = [x() for _ in range(4 - k)]; j = rng.choice([i for i in range(4) if i != k - 1])
                B_ = {"tied, prefix tied": pre + [a[k - 1]] + tail, "a_k differs, prefix tied": pre + [x()] + tail, "tied, digit k-1 differs": pre[:-1] + [x(), a[k - 1]] + tail, "tied, no other digit equal": [x() for _ in pre] + [a[k - 1]] + tail, "nothing equal": [x() for _ in range(4)],
                      "b_k equals another digit of a, prefix tied": pre + [a[j]] + tail, "b is a shifted by one place": a[1:] + [x()]}
                for c, b in B_.items(): conds[c].append((row(I4(a), I4(b), da=a, db=b), j))
            o = {}
            for c, lst in conds.items():
                q = runx(ids_t([t[0] for t in lst]), attn=True); p = PK(k); jj = torch.tensor([t[1] for t in lst], device=dev); o[c] = {"flag h10, h12": [R((q["hid"][l][:, p] @ D["u"][k][l] - D["coord"][k][l]).mean() / D["amt"][k][l]) for l in (10, 12)], "to the start token, to the aligned place": {f"{l}.{h}": [R(AP(q, l, h, p, 0).mean()), R(AP(q, l, h, p, 5 + k + MSRC[(l, h)]).mean())] for l, h in MH}}
                if c == "b_k equals another digit of a, prefix tied": o[c]["to the other match"] = {f"{l}.{h}": R(q["attn"][l][torch.arange(n, device=dev), h, p - C.attn_from, 6 + jj + MSRC[(l, h)]].mean()) for l, h in MH}
                if c == "b is a shifted by one place" and k < 4: o[c]["to the other match"] = {f"{l}.{h}": R(AP(q, l, h, p, 6 + k + MSRC[(l, h)]).mean()) for l, h in MH}
                neg = torch.tensor([t[0]["neg"] for t in lst], device=dev).bool(); eqv = torch.tensor([t[0]["a"] == t[0]["b"] for t in lst], device=dev); o[c]["sign right"] = R((((q["lg"].argmax(-1) == MINUS) == neg)[~eqv]).float().mean()) if (~eqv).any() else None
            r["conditions"][k] = o; log(f"match {key} conditions k={k}: {o}")
        # B. pattern or content? give the matching heads only the attention PATTERN of the other prompt of the pair (their values stay), or only the values
        for kind in ("local", "prefix"):
            for k in KS if kind == "local" else KS[1:]:
                P = flag_pairs(k, n, kind, 900 + k); it, iu = ids_of(P, 0), ids_of(P, 1); p = PK(k); u = D["u"][k][12]; rt, ru = runx(it, save=True, attn=True), runx(iu, save=True, attn=True); fl = lambda q: q["hid"][12][:, p] @ u; ft, fu = fl(rt), fl(ru); gap = (ft - fu).mean(); o = {"gap": R(gap)}
                pat = lambda src, hs: {l: [(h, p, src["attn"][l][:, h, p - C.attn_from]) for l_, h in hs if l_ == l] for l in {l_ for l_, _ in hs}}
                AOs = [6, 7, 8, 9, 10]; val = lambda src, hs: {l: [(slice(h, h + 1), [p], AOs, src["v"][l]) for l_, h in hs if l_ == l] for l in {l_ for l_, _ in hs}}
                sh2 = lambda q1, q2: [R((fl(q1) - fu).mean() / gap), R((ft - fl(q2)).mean() / gap)]
                for nm, hs in MSETS.items(): o["pattern of " + nm] = sh2(runx(iu, pp=pat(rt, hs)), runx(it, pp=pat(ru, hs)))
                allh = [(l, h) for l in range(LA) for h in range(NH)]; o["pattern of every head, layers 0-11"] = sh2(runx(iu, pp=pat(rt, allh)), runx(it, pp=pat(ru, allh)))
                o["values read by every head, layers 0-11"] = sh2(runx(iu, vp=val(rt, allh)), runx(it, vp=val(ru, allh))); o["values read by 9.11"] = sh2(runx(iu, vp=val(rt, [(9, 11)])), runx(it, vp=val(ru, [(9, 11)]))); o["values read by the nine matching heads"] = sh2(runx(iu, vp=val(rt, MH)), runx(it, vp=val(ru, MH)))
                r["pattern"][f"{kind} {k}"] = o; log(f"match {key} pattern {kind} k={k}: {o}")
                # C. what makes them match: swap one earlier head's output at the source position (key side) or at b_k (query side), and see how much of the attention difference goes away
                src = {t: 5 + k + MSRC[t] for t in MH}; at_ = lambda q, t: AP(q, t[0], t[1], p, src[t]).mean(); d0 = {t: at_(rt, t) - at_(ru, t) for t in MH}; pa, pn = 5 + k, 6 + k; sd = {"attention tied, untied": {f"{t[0]}.{t[1]}": [R(at_(rt, t)), R(at_(ru, t))] for t in MH}}
                rem = lambda q: {f"{t[0]}.{t[1]}": R((at_(rt, t) - at_(q, t)) / d0[t], 2) for t in MH if abs(d0[t]) > 0.05}
                for nm, ps in (("a_k", [pa]), ("the token after a_k", [pn]), ("b_k", [p])):
                    sd[f"whole residual at {nm}, before layer L"] = {l: rem(runx(it, attn=True, hooks=[res_hook(l, (lambda h, l=l: (lambda y: (y.__setitem__((slice(None), ps), ru["hid"][l][:, ps]), y)[1])(h.clone())))])) for l in (1, 2, 3, 5, 7, 9, 11)}
                lst = []
                for l in range(11):
                    for h in range(NH):
                        for nm, ps in (("a_k", pa), ("after a_k", pn), ("b_k", p)):
                            e_ = rem(runx(it, attn=True, zp={l: [(HS(h), ps, ru["z"][l])]})); lst += [(v, f"{l}.{h} at {nm}", t) for t, v in e_.items() if abs(v) > 0.1 and int(t.split(".")[0]) > l]
                sd["single heads that break the match"] = {t: sorted([x[:2] for x in lst if x[2] == t], key=lambda z: -abs(z[0]))[:8] for t in {x[2] for x in lst}}; r["sides"][f"{kind} {k}"] = sd; log(f"match {key} sides {kind} k={k}: {sd}"); res["models"][key] = r; dump("eq_match", res); del rt, ru
        # D. behaviour: at the tied places give the matching heads the pattern they have when the digits do NOT match (from a partner prompt with other digits in a)
        for k in (2, 3, 4, 5):
            rows = strat(k, n, 400 + k, eq=k == 5); pl = list(range(1, min(k, 5))); rng = random.Random(k); part = []
            for x_ in rows:
                a = x_["da"][:]
                for j in pl:
                    while a[j - 1] == x_["db"][j - 1]: a[j - 1] = dg(rng, j - 1)
                part.append(row(I4(a), I4(x_["db"]), da=a, db=x_["db"]))
            qp = runx(torch.cat([ids_t(part), with_answers(rows)[0][:, 24:]], 1), attn=True); kk = k if k < 5 else None; o = {}
            for nm, hs in {"none": [], **MSETS}.items():
                pp = {l: [(h, PK(j), qp["attn"][l][:, h, PK(j) - C.attn_from]) for l_, h in hs if l_ == l for j in pl] for l in {l_ for l_, _ in hs}}; m_, q = measure(D, rows, [], kk, pp=pp); m_["flag left at the tied places"] = [R(((q["hid"][12][:, PK(j)] @ D["u"][j][12]).mean() - D["coord"][j][12]) / D["amt"][j][12]) for j in pl]; o[nm] = m_
            r["behaviour"][f"stratum {k}"] = o; log(f"match {key} behaviour {k}: {o}")
        # E. the other way round: digit j decides; the matching heads at b_j are given the pattern of a tied prompt
        for j in (1, 2, 3):
            rows = strat(j, n, 950 + j); part = [row(I4(x_["db"][:j] + x_["da"][j:]), x_["b"], da=x_["db"][:j] + x_["da"][j:], db=x_["db"]) for x_ in rows]; ia = with_answers(rows)[0]; qp = runx(torch.cat([ids_t(part), ia[:, 24:]], 1), attn=True); o = {}
            for nm, hs in {"none": [], **MSETS}.items():
                pp = {l: [(h, PK(j), qp["attn"][l][:, h, PK(j) - C.attn_from]) for l_, h in hs if l_ == l] for l in {l_ for l_, _ in hs}}; m_, q = measure(D, rows, [], j, pp=pp); m_["flag at b_j"] = R(((q["hid"][12][:, PK(j)] @ D["u"][j][12]).mean() - D["coord"][j][12]) / D["amt"][j][12]); o[nm] = m_
            r["forge"][j] = o; log(f"match {key} forge {j}: {o}")
        # F. is it about numbers at all? the same positions filled with other tokens; the flag direction is the one found on digits in subtraction
        words = [t for w in "red cat sun map dog box car pen cup hat key bus tree fish road book lamp door ship star milk snow king gold rock wind sand leaf bird rain".split() for t in [T(" " + w)] if len(t) == 1]; words = [w[0] for w in words]; rng = random.Random(77)
        head_, tail_ = prompt("what is 1111-1111")[:6], prompt("what is 1111-1111")[15:]; WQ = T("Say") + T(" the") + T(" words"); assert len(head_) == 6 and len(tail_) == 9
        def fill(A, B, mid, h=head_): return h + A + [mid] + B + tail_
        gens = {"digits, minus (reference)": (DIG[1:], MINUS, head_), "digits, plus": (DIG[1:], T("+")[0], head_), "digits, times": (DIG[1:], T("*")[0], head_), "digits, comma": (DIG[1:], T(",")[0], head_), "letters, minus": ([T(c)[0] for c in "BCDFGHJKLMNPQRSTVWXZ"], MINUS, head_), "words, comma": (words, T(",")[0], head_), "words, 'Say the words'": (words, T(",")[0], head_[:3] + WQ if len(WQ) == 3 else head_)}
        for nm, (pool, mid, h_) in gens.items():
            o = {}
            for k in (2, 3, 4):
                tt, uu = [], []
                for _ in range(n):
                    A = rng.sample(pool, 5); B = A[:4]; tl = rng.sample([z for z in pool if z not in A], 4 - k) if len(pool) > 8 else [rng.choice([z for z in pool if z not in A]) for _ in range(4 - k)]; tt.append(fill(A[:4], A[:k] + tl, mid, h_)); uu.append(fill(A[:4], A[:k - 1] + [A[4]] + tl, mid, h_))
                qt, qu = runx(torch.tensor(tt, device=dev), attn=True), runx(torch.tensor(uu, device=dev), attn=True); p = PK(k); f_ = lambda q, l: q["hid"][l][:, p] @ D["u"][k][l]
                o[k] = {"flag gap h10, h12 (1 = digits in the map)": [R((f_(qt, l) - f_(qu, l)).mean() / D["amt"][k][l]) for l in (10, 12)], "AUC h12": R(auc1(torch.cat([f_(qt, 12), f_(qu, 12)]), torch.cat([torch.ones(n), torch.zeros(n)]).to(dev).bool())), "attention 9.10, 9.13 tied, untied": [[R(AP(q, 9, h, p, 6 + k).mean()) for q in (qt, qu)] for h in (10, 13)]}
            r["general"][nm] = o
        log(f"match {key} general: {r['general']}"); res["models"][key] = r; dump("eq_match", res)

# ------------------------------------------------------------------ fairer controls for stage use
def stage_ctrl():
    """The random direction in stage use is pushed after layers 9, 10 and 11, so its pushes add up to about twice the flag. Here the total push equals the flag's size (five random
    directions), and the neuron control uses the 300 neurons (outside the flag writers' top 300) that change most between tied and untied."""
    res = {"models": {}}; n = 60 if SMOKE else 1000
    for key in [m for m in MODS if m != "base"]:
        D = dirs(key); r = {}; lo = lambda j: 1 if j == 1 else 0; flagset = set([t for t in D["rank"] if t[0] >= 8][:300]); chg = sum(torch.stack([D["dact"][(k, l)].abs() * Ly[l].mlp.down_proj.weight.norm(dim=0) for l in range(8, LA)]) for k in KS)
        busy = [t for t in ((8 + i // NI, i % NI) for i in chg.flatten().argsort(descending=True).tolist()[:1000]) if t not in flagset][:300]
        for k in (2, 3, 4, 5):
            rows = strat(k, n, 400 + k, eq=k == 5); pl = list(range(1, min(k, 5))); db = torch.tensor([x["db"] for x in rows], device=dev); kk = k if k < 5 else None; o = {"none": measure(D, rows, [], kk)[0]}
            def push(vec, sign=-1.0):
                def mk(li):
                    def f(h):
                        h = h.clone()
                        for j in pl: h[:, PK(j)] += sign * (D["amt"][j][li] - (D["amt"][j][li - 1] if li > 10 else 0)) * vec(j)[li]
                        return h
                    return f
                return [res_hook(li, mk(li)) for li in (10, 11, 12)]
            o["flag pushed out, same schedule"] = measure(D, rows, push(lambda j: D["u"][j]), kk)[0]
            rs = [measure(D, rows, push(lambda j, s=s: {li: unit(rand(1, 1000 * s + j)[0]) for li in (10, 11, 12)}), kk)[0] for s in range(1, 6)]; o["random direction, same total size, 5 draws"] = rs
            hk = []
            for l in range(8, LA):
                ix = [m_ for l_, m_ in busy if l_ == l]
                if ix: ix = torch.tensor(ix, device=dev); hk.append(neuron_hook(l, [PK(j) for j in pl], ix, torch.stack([D["off"][(j, l)][db[:, j - 1] - lo(j)][:, ix] for j in pl], 1)))
            o["300 other neurons that change most"] = measure(D, rows, hk, kk)[0]; r[f"stratum {k}"] = o; log(f"ctrl {key} {k}: {o}")
        res["models"][key] = r; dump("eq_ctrl", res)

# ------------------------------------------------------------------ the four quarter-turn neurons of MLP 9 (3119, 3263, 864, 239): gate reads a_k as a wave, up reads b_k as the same wave
FOUR = [(9, 3119), (9, 3263), (9, 864), (9, 239)]
def stage_four():
    """How much of the mod-10 circle code of a_k - b_k (one turn per ten) at b_k, and of the equal flag, do these four neurons carry? They are set to their overall mean at b_k; control: 5 draws of
    four other MLP 9 neurons with the largest activation change between tied and untied."""
    res = {"models": {}}; per = 6 if SMOKE else 40
    for key in [m for m in MODS if m != "G50"]:
        D = dirs(key); r = {}
        for k in KS:
            nl = 9 if k == 1 else 10; lo = 1 if k == 1 else 0; rows = balanced(k, per, "tied", 1100 + k); ids = ids_t(rows); p = PK(k); c = torch.tensor([(x["da"][k - 1] - lo) * nl + x["db"][k - 1] - lo for x in rows], device=dev); half = torch.arange(len(rows), device=dev) % 2 == 0
            xs = torch.arange(lo, 10, device=dev).float(); th = 2 * math.pi * (xs[:, None] - xs[None]).flatten() / 10; W_ = torch.stack([torch.cos(th), torch.sin(th)]); W_ = W_ - W_.mean(1, keepdim=True)
            S = cap_at(ids, p); act = mlp_parts(9, S["mid"][:, 9])[2]; chg = (D["dact"][(k, 9)].abs() * Ly[9].mlp.down_proj.weight.norm(dim=0)).argsort(descending=True).tolist(); busy = [i for i in chg if i not in [n_ for _, n_ in FOUR]][:40]; rg = random.Random(3)
            def meas(ix):
                hk = [neuron_hook(9, p, torch.tensor(ix, device=dev), act[:, ix].mean(0))] if ix else []; H = [torch.cat(t) for t in zip(*[(lambda h: (h[9][:, p], h[10][:, p], h[12][:, p]))(runx(ids[i:i + 400], hooks=hk)["hid"]) for i in range(0, len(ids), 400)])]; o = []
                for li, X in ((10, H[1] - H[0]), (12, H[2])):          # circle written in layer 9; circle and flag after layer 11
                    A, B = (split(table(X[h_], c[h_], nl * nl))[3].reshape(nl * nl, -1) for h_ in (half, ~half)); o.append(((W_ @ A) * (W_ @ B)).sum().item())
                    o.append((flag(table(X, c, nl * nl)) @ D["u"][k][12]).item())
                return o
            b0 = meas([]); f = lambda o: [R(x / y) for x, y in zip(o, b0)]
            r[k] = {"cols": "left over: circle written in layer 9, flag written in layer 9 (along u12), circle after layer 11, flag after layer 11", "four neurons fixed": f(meas([n_ for _, n_ in FOUR])), "four other busy neurons fixed, 5 draws": [f(meas(rg.sample(busy, 4))) for _ in range(5)], "whole MLP 9 fixed": f(meas(list(range(NI))))}; log(f"four {key} {k}: {r[k]}")
        res["models"][key] = r; dump("eq_four", res)

# ------------------------------------------------------------------ what do the wrong answers look like?
def stage_err():
    """Greedy answers with the flag removed at the tied places (everywhere, or only from what layer 10 / layer 12 reads): is the sign wrong, the number of digits, or the digits?"""
    res = {"models": {}}; n = 60 if SMOKE else 500
    for key in [m for m in MODS if m != "base"]:
        D = dirs(key); r = {}
        for k in (2, 3, 4, 5):
            rows = strat(k, n, 1300 + k, eq=k == 5); pl = list(range(1, min(k, 5))); o = {}
            def rem_all():
                def mk(li):
                    def f(h):
                        h = h.clone()
                        for j in pl: x = h[:, PK(j)]; h[:, PK(j)] = x + (D["coord"][j][li] - x @ D["u"][j][li])[:, None] * D["u"][j][li]
                        return h
                    return f
                return [res_hook(li, mk(li)) for li in range(10, 17)]
            for nm, hk in {"none": [], "flag removed": rem_all(), "only from what layer 10 copies (10.2)": kv_hooks(D, 10, "v", pl), "only from what layer 12 copies (12.8)": kv_hooks(D, 12, "v", pl), "only from where layer 12 looks (12.8)": kv_hooks(D, 12, "k", pl)}.items():
                ids = ids_t(rows); out = []
                for _ in range(6): t = runx(ids, hooks=hk)["last"][:, -1] @ model.lm_head.weight.T; t = t.argmax(-1); out.append(t); ids = torch.cat([ids, t[:, None]], 1)
                txt = [tok.decode(x) for x in torch.stack(out, 1).tolist()]; got = [re.match(r"-?\d+", t) for t in txt]; got = [m.group() if m else "" for m in got]; tr = [str(x["a"] - x["b"]) for x in rows]; dl = [len(g.lstrip("-")) - len(t.lstrip("-")) for g, t in zip(got, tr)]
                o[nm] = {"right": R(np.mean([g == t for g, t in zip(got, tr)])), "sign right": R(np.mean([(g[:1] == "-") == (t[:1] == "-") for g, t in zip(got, tr)])), "number of digits: too few, right, too many": [R(np.mean([d < 0 for d in dl])), R(np.mean([d == 0 for d in dl])), R(np.mean([d > 0 for d in dl]))],
                         "digits right given right length": R(np.mean([g.lstrip("-") == t.lstrip("-") for g, t, d in zip(got, tr, dl) if d == 0] or [0])), "examples": [f"{x['a']}-{x['b']} = {t}, wrote {g}" for x, t, g in zip(rows, tr, got) if g != t][:12]}
            r[f"stratum {k}"] = o; log(f"err {key} {k}: {o}")
        res["models"][key] = r; dump("eq_err", res)

C.attn_from = 6
for st in ST: log("=== stage", st); {"map": stage_map, "path": stage_path, "use": stage_use, "match": stage_match, "ctrl": stage_ctrl, "four": stage_four, "err": stage_err}[st]()
log("ALL DONE")
