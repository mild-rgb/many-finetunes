"""A small copy of Qwen2.5-0.5B-Instruct that only has to do "what is a+b" and "what is a-b", for the interactive page (page/).

Start  : the residual stream is kept in its top R directions on such prompts, every MLP keeps its N most active neurons (named clock and
         minus-sign neurons always, with their real output weights), neurons that do not vary are replaced by their average per kind of token.
         All 24 layers and all 14 heads stay. The first six tokens never change, so their keys and values are stored from the full model.
Then   : fitted to the full model by gradient descent (first layer by layer, then as a whole) on three things at once: the next-token probabilities, the residual stream after every
         layer (inside the R directions), and the attention pattern of every head.
Check  : on fresh questions, written answers, probabilities, attention and stream against the full model, also after rounding to 8 bits.
Readers: linear predictors for the page: the digit after each layer, the clock hands (period 10, 5, 2), "is it a minus", "is b larger".
Usage  : python shrink.py OUT_DIR [R] [N] [STEPS]
"""
from smallnet import *
OUT = sys.argv[1]; R_, N_, STEPS = (int(sys.argv[i]) if len(sys.argv) > i else d for i, d in ((2, 320), (3, 768), (4, 4000))); os.makedirs(OUT, exist_ok=True)
torch.set_float32_matmul_precision("high")
g = random.Random(0); POOL = [question(g) for _ in range(140000)]; half = 60000; own = decode(POOL[:half], full); log("full model answered", half)
DATA = [build(q, a) for q, a in zip(POOL[:half], own)] + [build(q, true_ids(q)) for q in POOL[half:]]; g.shuffle(DATA); log("tokens", sum(len(i) - NP for i, _ in DATA))

# ---------------------------------------------------------------- statistics of the full model on the changing tokens
C = torch.zeros(48, 896, 896, device=dev); G = [torch.zeros(4864, 4864, device=dev) for _ in range(24)]; U1 = torch.zeros(24, 17, 4864, device=dev); cnt = torch.zeros(17, device=dev); mass = torch.zeros(E.shape[0], device=dev); mid = {}
torch.set_float32_matmul_precision("highest"); G = [x.double() for x in G]; M0 = torch.zeros(24, 17, 4864, device=dev); c0 = torch.zeros(17, device=dev)          # first the averages, so that the sums below stay small and exact
for s in range(0, 3000, 300):
    I, K, n = pad(DATA[s:s + 300]); m = K >= 0; m[:, :NP] = False; k = K[m]; c0 += torch.bincount(k, minlength=17); run(I, neur=lambda l, u: (M0[l].index_add_(0, k, u[m]), u)[1])
M0 /= c0.clamp(min=1)[None, :, None]
for s in range(0, 12000, 300):
    I, K, n = pad(DATA[s:s + 300]); m = K >= 0; m[:, :NP] = False; k = K[m]; cnt += torch.bincount(k, minlength=17); prev = [E[I][m]]
    def stat(x, i): x = x / x.norm(dim=-1, keepdim=True); C[i] += x.T @ x
    def neur(l, u): u = u[m] - M0[l][k]; G[l] += u.T @ u; U1[l].index_add_(0, k, u)
    def resid(l, x): x = x[m]; l < 23 and stat(x, 2 * l + 2); mid[l] = x
    stat(prev[0], 0); h = run(I, neur=neur, resid=resid); a = m & (K >= 10); mass += (h[a] @ E.T).softmax(-1).sum(0); C[47] += (lambda x: x.T @ x)(mid[23] / mid[23].norm(dim=-1, keepdim=True))
C[1:46:2] = (C[0:45:2] + C[2:47:2]) / 2                                                     # the state between attention and MLP: close to both sides
ev, U = torch.linalg.eigh(C.sum(0)); U = U[:, -R_:].flip(1); log(f"{R_} directions hold {ev[-R_:].sum() / ev.sum():.5f} of the stream"); VOC = list(dict.fromkeys(DGL + T1("+") + [MINUS, MSP] + SUF + [DOT] + mass.topk(120).indices.tolist())); log("output tokens", len(VOC), f"mass {mass[VOC].sum() / mass.sum():.4f}")
VT = torch.tensor(VOC, device=dev); LUT = torch.zeros(E.shape[0], dtype=torch.long, device=dev); LUT[VT] = torch.arange(len(VOC), device=dev)
with torch.no_grad():                                                                       # keys and values of the fixed first tokens
    pk, pv = [], []; x = E[torch.tensor([PRE], device=dev)]; st = {}; run(torch.tensor([PRE], device=dev), resid=lambda l, z: st.__setitem__(l, z)); c_, s_ = rope(NP, x.dtype)
    for l in range(24): h = rms(x if l == 0 else st[l - 1], W[f"layers.{l}.input_layernorm.weight"]); f = lambda n: F.linear(h, W[f"layers.{l}.self_attn.{n}_proj.weight"], W[f"layers.{l}.self_attn.{n}_proj.bias"]).view(NP, 2, 64).transpose(0, 1); k = f("k"); pk.append(k * c_ + rot(k) * s_); pv.append(f("v"))
P = {"emb": E[VT] @ U, "norm": torch.ones(49, device=dev)}; NEU = []
def reader(M, i): Ci = C[i]; Z = U.T @ Ci @ U; return M @ (U + (Ci @ U - U @ Z) @ torch.linalg.inv(Z + 1e-3 * Z.diagonal().mean() * torch.eye(R_, device=dev)))   # plain projection plus what the lost directions share with the kept ones
for l in range(24):
    p = f"layers.{l}."; nm = W[p + "input_layernorm.weight"]
    for n in "qkv": P[f"{n}{l}"] = reader(W[p + f"self_attn.{n}_proj.weight"] * nm, 2 * l); P[f"b{n}{l}"] = W[p + f"self_attn.{n}_proj.bias"].clone()
    P[f"o{l}"] = U.T @ W[p + "self_attn.o_proj.weight"]; nm = W[p + "post_attention_layernorm.weight"]; D = U.T @ W[p + "mlp.down_proj.weight"]; mu = (U1[l] / cnt.clamp(min=1)[:, None]).double(); Gc = G[l] - (mu * cnt[:, None]).T @ mu; mu = mu.float() + M0[l]
    imp = Gc.diagonal().clamp(min=0).float() * D.pow(2).sum(0); fx = KEEP.get(l, []); imp[fx] = math.inf; S = imp.topk(N_).indices; S = torch.cat([torch.tensor(fx, device=dev, dtype=torch.long), S[~torch.isin(S, torch.tensor(fx, device=dev))]]); q = len(fx); NEU.append(S.tolist())
    T = D.clone(); T[:, fx] = 0; Sf = S[q:]; Gs = Gc[Sf][:, Sf]; Ds = torch.linalg.solve(Gs + 1e-3 * Gs.diagonal().mean() * torch.eye(len(Sf), device=dev), Gc[Sf] @ T.T.double()).T.float(); Dn = torch.cat([D[:, fx], Ds], 1)
    for a, n in (("g", "gate"), ("u", "up")): P[a + str(l)] = reader(W[p + f"mlp.{n}_proj.weight"][S] * nm, 2 * l + 1)
    P[f"d{l}"] = Dn; P[f"t{l}"] = mu @ D.T - mu[:, S] @ Dn.T
P["out"] = reader(E[VT] * W["norm.weight"], 47); P = {k: v.clone().contiguous().requires_grad_() for k, v in P.items()}; log("parameters", sum(v.numel() for v in P.values()) / 1e6, "M"); del G, C; torch.cuda.empty_cache()

NET = dict(P=P, pk=pk, pv=pv, LUT=LUT)
@torch.no_grad()
def teach(I, K):
    X, A = [], []; h = run(I, resid=lambda l, x: X.append(x[:, NP:] @ U), att=lambda l, a: A.append(a[:, :, NP:].clone())); return h[:, NP:] @ E[VT].T, X, A
kw = torch.ones(24, 14, device=dev)
for l, h in KEY: kw[l, h] = 8
var = None; LAST = [0] * 24
def loss_of(I, K, feed=False):
    global var
    Lt, Xt, At = teach(I, K); L, Z, A = small(NET, I, K, True, feed=Xt if feed else None); m = K[:, NP:] >= 0; a = m & (K[:, NP:] >= 10); kd = K[:, NP:][m]
    if var is None: var = [torch.stack([(x[m][kd == t] - x[m][kd == t].mean(0)).pow(2).sum() for t in kd.unique()]).sum().item() / int(m.sum()) for x in Xt]
    kl = F.kl_div(L[a].log_softmax(-1), Lt[a].log_softmax(-1), log_target=True, reduction="batchmean"); st = [(z[m] - x[m]).pow(2).sum(-1).mean() / v for z, x, v in zip(Z, Xt, var)]; LAST[:] = [float(x) for x in st]; st = sum(st) / 24; at = sum(((p - q).pow(2).sum(-1).transpose(1, 2)[m].mean(0) * kw[l]).sum() for l, (p, q) in enumerate(zip(A, At))) / kw.sum(); return kl, st, at
def answers(PP): return lambda I, K, p: VT[small({**NET, "P": PP}, I, K)[torch.arange(len(I)), p - NP].argmax(-1)]
g = random.Random(99); TEST = [question(g) for _ in range(3000)]; ref = decode(TEST, full)
def check(PP, tag):
    o = decode(TEST, answers(PP)); same = np.array([txt(a) == txt(b) for a, b in zip(o, ref)]); r = lambda f: f"{same[[i for i, q in enumerate(TEST) if f(q)]].mean():.3f}"; ac = lambda O: np.mean([txt(a) == str(true(q)) for a, q in zip(O, TEST)])
    log(f"{tag}: same answer as the full model {same.mean():.4f} | + {r(lambda q: q[1] == '+')} -, not negative {r(lambda q: q[1] == '-' and true(q) >= 0)} negative {r(lambda q: true(q) < 0)} | up to 2 digits {r(lambda q: max(q[0], q[2]) < 100)} 5 digits {r(lambda q: max(q[0], q[2]) > 9999)} | right: small {ac(o):.3f} full {ac(ref):.3f}")
torch.set_float32_matmul_precision("high")
with torch.no_grad(): check(P, "before fitting")
torch.set_grad_enabled(True); opt = torch.optim.Adam([{"params": [v], "size": v.detach().pow(2).mean().sqrt().item()} for v in P.values()], betas=(.9, .99)); rnd = random.Random(5); WARM = STEPS // 8     # steps are relative to the size of each matrix. first eighth: every layer starts from the full model's state
for step in range(STEPS):
    f = min(1, (step + 1) / 100) * (0.5 + 0.5 * math.cos(math.pi * step / STEPS)) + .01
    for gr in opt.param_groups: gr["lr"] = 4e-3 * f * gr["size"]
    I, K, _ = pad(rnd.sample(DATA, 192)); kl, st, at = loss_of(I, K, feed=step < WARM); (kl + st + 10 * at).backward(); torch.nn.utils.clip_grad_norm_(list(P.values()), 1.0); opt.step(); opt.zero_grad(set_to_none=True)
    if step % 250 == 0 or step < 500 and step % 50 == 0 or step == STEPS - 1: log(f"step {step} kl {kl.item():.4f} stream {st.item():.4f} (worst layer {max(range(24), key=lambda l: LAST[l])}: {max(LAST):.3f}) attention {at.item():.5f}")
    if step % 1000 == 999:
        with torch.no_grad(): check(P, f"step {step + 1}")
torch.set_grad_enabled(False); P = {k: v.detach() for k, v in P.items()}; torch.save(dict(P=P, U=U, VOC=VOC, NEU=NEU, pk=pk, pv=pv, R=R_, N=N_), f"{OUT}/small.pt"); log("SHRINK DONE")
