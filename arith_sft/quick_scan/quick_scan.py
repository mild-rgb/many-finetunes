"""Comparator scan: is there a sign comparator like the one in Qwen2.5-0.5B (RESEARCH_STORY.md, Ch. 9-12) in another model, and where?

    python quick_scan.py MODEL_ID OUT [stage ...]

Works on any HuggingFace causal LM with Llama-style blocks (model.model.layers[i].self_attn.{q,k,v,o}_proj, .mlp): Qwen, Llama, Gemma, Mistral.
Prompts are "what is X-Y" in the model's chat format with the reply started for it ("The answer is "). A prompt is "neg" when X < Y.
Every set is made of minimal pairs: the prompt X-Y and its partner Y-X (same digits, order swapped).
    LD = best logit of a minus token - best logit of a digit token, at the last prompt position      (LD > 0: the model writes "-")
    "share of the gap moved" by a patch = how far LD moves toward the partner prompt's LD when activations are copied from the partner

Stages
  beh         LD, AUC and "-" rate for operand lengths 2..8 and two prefills ("The answer is " / "The answer is"); picks the prefill
  cal         CALIBRATE on stratified pairs (operands share the first k digits, differ at digit k): class means of the residual stream at
              every layer and position -> the verdict directions V (neg - pos), their held-out AUC, the (x_k, y_k) cell means at the
              deciding digit and the step / clock directions fitted to them.  Writes V.pt, Xtest.pt, E.pt
  locate      LOCATE: copy the residual stream from the partner prompt at one layer and one group of positions (first operand, second
              operand, its last token, the answer position ...). Also: replace only the component along V
  comp        CONFIRM: the same patch for every attention head (its output at one group of positions), every MLP and every attention layer
  weights     SCORE: V multiplied into the weights. For each head: does its OV matrix carry the verdict from Y's last token to the
              answer position (copy), from the deciding digit to Y's last token (collect)? For each MLP: how much of its output
              weight lies along V. No forward passes
  sig         signatures: attention patterns (place matching, collect, bus), step vs clock ablation at the deciding digit, first-
              differing-place regression
  transplant  push the verdict direction at Y's last token (one token, one layer) and score the teacher-forced answer digits on longer
              operands (the Chapter 12 test)
  transfer    carry V from a reference model (REF=its OUT dir) through a map fitted on the token embeddings alone, and test it here

Env: SMOKE=1, SCAN_D (operand length for cal), SCAN_NK (pairs per stratum), SCAN_NP (patch pairs per stratum), SCAN_BS, SCAN_BSH,
     SCAN_DTYPE (float32 | bfloat16), SCAN_PF (force the prefill: sp | nosp), REF (transfer), SCAN_UPLOAD=repo:path (HF upload of the json files)
"""
import os, sys, json, math, time, random, re
from collections import Counter
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers; transformers.logging.set_verbosity_error()

MID, OUT = sys.argv[1], sys.argv[2]
STAGES = sys.argv[3:] or ["beh", "cal", "locate", "comp", "weights", "sig", "transplant"]
E = os.environ.get
SMOKE = bool(E("SMOKE")); dev = "cuda" if torch.cuda.is_available() else "cpu"
os.makedirs(OUT, exist_ok=True); torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = True; torch.backends.cudnn.allow_tf32 = True
T0 = time.time(); logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = f"[{(time.time() - T0) / 60:5.1f} min] " + " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
def R(x, k=4):
    if isinstance(x, torch.Tensor): x = x.detach().float().cpu().tolist()
    if isinstance(x, (list, tuple)): return [R(v, k) for v in x]
    if isinstance(x, dict): return {a: R(b, k) for a, b in x.items()}
    if isinstance(x, float): return None if (math.isnan(x) or math.isinf(x)) else round(x, k)
    return x
def dump(name, obj):
    json.dump(R(obj), open(f"{OUT}/{name}.json", "w")); log(f"wrote {name}.json ({os.path.getsize(f'{OUT}/{name}.json') / 1e6:.2f} MB)")
    if E("SCAN_UPLOAD"):
        try:
            from huggingface_hub import HfApi
            repo, path = E("SCAN_UPLOAD").split(":")
            HfApi().upload_folder(repo_id=repo, folder_path=OUT, path_in_repo=path, allow_patterns=["*.json", "*.txt"], commit_message=f"comparator_scan {MID}: {name}")
        except Exception as e: log("UPLOAD FAILED", repr(e)[:300])
def load(name):
    p = f"{OUT}/{name}.json"; return json.load(open(p)) if os.path.exists(p) else None

# ------------------------------------------------------------------ model
tok = AutoTokenizer.from_pretrained(MID)
DT = {"float32": torch.float32, "bfloat16": torch.bfloat16, "float16": torch.float16}[E("SCAN_DTYPE", "float32")]
model = AutoModelForCausalLM.from_pretrained(MID, dtype=DT, attn_implementation="eager").to(dev).eval()
base = model.model; layers = base.layers; lm_head = model.get_output_embeddings()
NL = len(layers); DM = model.config.hidden_size; NH = model.config.num_attention_heads
oproj = [l.self_attn.o_proj for l in layers]; HD = oproj[0].in_features // NH; KV = layers[0].self_attn.v_proj.out_features // HD
GEM = hasattr(layers[0], "pre_feedforward_layernorm")          # Gemma-2 blocks: extra norms after attention and after the MLP
BS = int(E("SCAN_BS", 500)); BSH = int(E("SCAN_BSH", 3000))
log(f"{MID}: {NL} layers, width {DM}, {NH} heads x {HD}, {KV} kv heads, dtype {DT}, params {sum(p.numel() for p in model.parameters()) / 1e9:.2f}B")

vocab = tok.convert_ids_to_tokens(list(range(len(tok))))
nrm = lambda t: t.replace("\u0120", " ").replace("\u2581", " ") if isinstance(t, str) else ""
MINUS = torch.tensor([i for i, t in enumerate(vocab) if re.fullmatch(r" ?-[0-9]{0,3}", nrm(t))], device=dev)
DIGS = [i for i, t in enumerate(vocab) if re.fullmatch(r" ?[0-9]{1,3}", nrm(t))]
SPACE = [i for i, t in enumerate(vocab) if nrm(t) == " "]
PFS = {"sp": "The answer is ", "nosp": "The answer is"}
COMP = {"sp": torch.tensor(DIGS, device=dev), "nosp": torch.tensor(DIGS + SPACE, device=dev)}      # what a non-negative answer starts with
log("minus tokens", [vocab[i] for i in MINUS.tolist()][:12], "| digit tokens", len(DIGS), "| space tokens", [vocab[i] for i in SPACE][:4])

def chat(q, pf):
    ml = MID.lower()
    if "qwen" in ml or "smollm" in ml:                                                                   # ChatML with no system prompt, as in the repo
        s = f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n" + ("<think>\n\n</think>\n\n" if "qwen3" in ml else "")
    elif tok.chat_template: s = tok.apply_chat_template([{"role": "user", "content": q}], tokenize=False, add_generation_prompt=True)
    else: s = f"Question: {q}\nAnswer: "
    return s + PFS[pf]

def mk(x, y, pf, op="-", ans=None):
    """One prompt. Returns token ids and the token positions of X, the operator and Y; xpl[j] = index (within X's tokens) of the token holding digit j."""
    q = f"what is {x}{op}{y}"; s = chat(q, pf); i0 = s.rindex(q) + 8; sx, sy = str(x), str(y)
    enc = tok(s, add_special_tokens=False, return_offsets_mapping=True); ids, off = enc["input_ids"], enc["offset_mapping"]
    span = lambda lo, hi: [t for t, (u, v) in enumerate(off) if v > u and u < hi and v > lo]
    ax, ao, ay = i0, i0 + len(sx), i0 + len(sx) + len(op)
    xp, opp, yp = span(ax, ao), span(ao, ay), span(ay, ay + len(sy))
    if set(xp) & set(opp) or set(opp) & set(yp) or set(xp) & set(yp): return None
    place = lambda toks, lo, n: tuple(next(i for i, t in enumerate(toks) if off[t][0] <= lo + c < off[t][1]) for c in range(n))
    r = dict(ids=ids, xp=tuple(xp), opp=tuple(opp), yp=tuple(yp), xpl=place(xp, ax, len(sx)), ypl=place(yp, ay, len(sy)), x=x, y=y)
    if ans is None: r["T"] = len(ids)
    else:                                                                                               # answer tokens as the model would write them after the prefill
        at = ("" if s.endswith(" ") else " ") + ans; ea = tok(at, add_special_tokens=False, return_offsets_mapping=True); T = len(ids)
        sgn = [T + t for t, (u, v) in enumerate(ea["offset_mapping"]) if "-" in at[u:v]]; r["ids"] = ids + ea["input_ids"]; r["T"] = T
        r["sign"] = tuple(sgn); r["dig"] = tuple(t for t in range(T, len(r["ids"])) if t not in sgn); r["len"] = len(r["ids"])
    return r

class Set: pass
def build(pairs, pf, op="-", ans=None):
    """pairs: (a, b, k) with a < b. Rows 0..n-1 are a-b (neg), rows n..2n-1 the partners b-a (pos). Only the most common token layout is kept."""
    n = len(pairs)
    rows = [mk(a, b, pf, op, None if ans is None else ans(a, b)) for a, b, k in pairs] + [mk(b, a, pf, op, None if ans is None else ans(b, a)) for a, b, k in pairs]
    key = lambda r: (r["T"], r["xp"], r["opp"], r["yp"], r["xpl"], r["ypl"]) + ((r["len"], len(r["sign"])) if ans is not None else ())
    if ans is None:
        modal = Counter(key(r) for r in rows if r).most_common(1)[0][0]
        keep = [i for i in range(n) if rows[i] and rows[i + n] and key(rows[i]) == modal and key(rows[i + n]) == modal]
    else:                                                                                               # neg and pos rows have different lengths
        mn = Counter(key(r) for r in rows[:n] if r).most_common(1)[0][0]; mp = Counter(key(r) for r in rows[n:] if r).most_common(1)[0][0]
        keep = [i for i in range(n) if rows[i] and rows[i + n] and key(rows[i]) == mn and key(rows[i + n]) == mp]
    S = Set(); m = S.n = len(keep); S.N = 2 * m; S.pf = pf; S.kept = m / n
    rr = [rows[i] for i in keep] + [rows[i + n] for i in keep]; S.rows = rr
    if ans is None: S.ids = torch.tensor([r["ids"] for r in rr], device=dev)
    S.neg = torch.arange(2 * m, device=dev) < m; S.partner = torch.cat([torch.arange(m) + m, torch.arange(m)]).to(dev)
    S.sg = torch.where(S.neg, 1.0, -1.0); S.k = torch.tensor([pairs[i][2] for i in keep] * 2, device=dev)
    r0 = rr[0]; S.T, S.xp, S.opp, S.yp, S.xpl, S.ypl = r0["T"], list(r0["xp"]), list(r0["opp"]), list(r0["yp"]), list(r0["xpl"]), list(r0["ypl"])
    dg = lambda v: [int(c) for c in str(v)]
    if len({len(str(r["x"])) for r in rr} | {len(str(r["y"])) for r in rr}) == 1:
        S.xd = torch.tensor([dg(r["x"]) for r in rr], device=dev); S.yd = torch.tensor([dg(r["y"]) for r in rr], device=dev)
    return S
def sub(S, pi):
    pi = list(pi); m = len(pi); r = torch.tensor(pi + [i + S.n for i in pi], device=dev)
    Q = Set(); Q.__dict__.update(S.__dict__); Q.n = m; Q.N = 2 * m; Q.ids = S.ids[r]; Q.k = S.k[r]; Q.xd = S.xd[r]; Q.yd = S.yd[r]
    Q.neg = torch.arange(2 * m, device=dev) < m; Q.partner = torch.cat([torch.arange(m) + m, torch.arange(m)]).to(dev); Q.sg = torch.where(Q.neg, 1.0, -1.0)
    Q.rows = [S.rows[i] for i in r.tolist()]
    if hasattr(S, "train"): Q.train = S.train[r]
    return Q

def num(D, rng): return rng.randint(0, 9) if D == 1 else rng.randint(10 ** (D - 1), 10 ** D - 1)
def same_k(D, k, rng):
    """a < b with D digits each: the first k digits are shared, digit k differs, the rest is random."""
    pre = [rng.randint(1 if j == 0 else 0, 9) for j in range(k)]
    u, v = sorted(rng.sample(range(1 if k == 0 else 0, 10), 2))
    ra = [rng.randint(0, 9) for _ in range(D - k - 1)]; rb = [rng.randint(0, 9) for _ in range(D - k - 1)]
    j = lambda d: int("".join(map(str, d)))
    return j(pre + [u] + ra), j(pre + [v] + rb), k
def rand_pairs(D, n, rng, mind=1):
    out = []
    while len(out) < n:
        a, b = num(D, rng), num(D, rng)
        if abs(a - b) >= mind:
            a, b = min(a, b), max(a, b); out.append((a, b, next(i for i in range(D) if str(a)[i] != str(b)[i])))
    return out

# ------------------------------------------------------------------ forward passes and hooks
def run(ids, hooks=(), attn=False, hs=False):
    hd = [m.register_forward_pre_hook(f) if pre else m.register_forward_hook(f) for m, f, pre in hooks]
    try: return base(input_ids=ids, output_attentions=attn, output_hidden_states=hs)
    finally:
        for h in hd: h.remove()
def ldof(out, pf, pos=-1):
    lg = lm_head(out.last_hidden_state[:, pos]).float(); return lg[:, MINUS].max(1).values - lg[:, COMP[pf]].max(1).values
def LD(S, hookf=None):
    o = []
    for i in range(0, S.N, BS):
        sl = slice(i, min(S.N, i + BS)); o.append(ldof(run(S.ids[sl], hookf(sl) if hookf else ()), S.pf))
    return torch.cat(o)
def run_hs_with(ids, pos, hooks=()):
    """Residual stream at positions pos: [B, NL+1, P, d]. Index 0 = embeddings, index l+1 = output of block l (before the final norm)."""
    st = [None] * NL
    def mkf(l):
        def f(m, i, o): st[l] = (o[0] if isinstance(o, tuple) else o)[:, pos]
        return f
    out = run(ids, list(hooks) + [(layers[l], mkf(l), False) for l in range(NL)], hs=True)
    return out, torch.stack([out.hidden_states[0][:, pos]] + st, 1)
run_hs = run_hs_with
def part(S, C, sl, l, pi):
    """Cached activations C of the partner prompts of rows sl, at layer l and position indices pi (on the model's device)."""
    return C[S.partner[sl].to(C.device), l][:, pi].to(dev)
def h_res(l, pos, fn):
    """Hook on block l's output: h[:, pos] = fn(h[:, pos])."""
    def f(m, i, o):
        h = (o[0] if isinstance(o, tuple) else o).clone(); h[:, pos] = fn(h[:, pos]).to(h.dtype)
        return (h,) + tuple(o[1:]) if isinstance(o, tuple) else h
    return (layers[l], f, False)
def auc(s, y):
    s = s.float(); r = s.argsort(0).argsort(0).float() + 1; n1 = y.sum(); n0 = (~y).sum()
    return (r[y].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0).clamp(min=1)
def stats(ld, S, mask=None):
    neg = S.neg if mask is None else S.neg[mask]; ld = ld if mask is None else ld[mask]
    return dict(ld_neg=ld[neg].mean().item(), ld_pos=ld[~neg].mean().item(), gap=(ld[neg].mean() - ld[~neg].mean()).item(), auc=auc(ld, neg).item(),
                minus_on_neg=(ld[neg] > 0).float().mean().item(), minus_on_pos=(ld[~neg] > 0).float().mean().item(), n=int(neg.sum()))
def frac(ld, S, mask=None):
    """Share of the LD gap moved toward the partner prompt (1 = the patch turns the prompt into its partner, as far as LD goes)."""
    a = S.sg * (S.ld0 - ld); b = S.sg * (S.ld0 - S.ld0[S.partner])
    if mask is not None: a, b = a[mask], b[mask]
    return (a.sum() / b.sum()).item()
unit = lambda v: v / v.norm(dim=-1, keepdim=True).clamp(min=1e-8)

# ------------------------------------------------------------------ the calibration set (shared by most stages)
def pick_pf():
    if E("SCAN_PF"): return E("SCAN_PF")
    b = load("beh"); return b["pf"] if b else "sp"
def cal_set():
    pf = pick_pf(); dpt = len(mk(1234, 5678, pf)["xp"]) == 4                      # one digit per token?
    D = int(E("SCAN_D", 4 if dpt else 6)); NK = int(E("SCAN_NK", 40 if SMOKE else 500)); rng = random.Random(7)
    S = build([same_k(D, k, rng) for k in range(D) for _ in range(NK)], pf)
    S.D = D; S.DPT = len(S.xp) == D and len(S.yp) == D
    S.train = (torch.arange(S.n, device=dev) % 5 != 0).repeat(2)
    S.p0 = S.xp[0] - 1; S.POS = list(range(S.p0, S.T)); S.pb = S.yp[-1]
    S.kb = [k for k in range(D) if S.ypl[k] < len(S.yp) - 1] or list(range(D))      # strata whose deciding digit is not in Y's last token
    S.q = [S.yp[S.ypl[k]] for k in range(D)]                                        # position of Y's token that holds digit k
    names = []
    for p in S.POS: names.append(f"x{S.xp.index(p)}" if p in S.xp else "op" if p in S.opp else f"y{S.yp.index(p)}" if p in S.yp else "ANS" if p == S.T - 1 else repr(vocab[S.ids[0, p]]))
    S.names = names
    log(f"cal set: D={D}, prefill {pf!r}, {S.n} pairs kept ({S.kept:.2f}), T={S.T}, one digit per token: {S.DPT}, positions {names}")
    return S
def patch_set(S, per_k=None):
    per_k = per_k or int(E("SCAN_NP", 8 if SMOKE else 50)); pi = []
    for k in range(S.D):
        c = [i for i in range(S.n) if not S.train[i] and S.k[i] == k][:per_k]; pi += c
    return sub(S, pi)
def groups(S):
    return {"a_op": S.xp + S.opp, "a": S.xp, "op": S.opp, "b": S.yp, "b_notlast": S.yp[:-1], "b_last": [S.yp[-1]],
            "mid": list(range(S.yp[-1] + 1, S.T - 1)), "last": [S.T - 1]}

# ------------------------------------------------------------------ beh
def stage_beh():
    res = {}; NB = 40 if SMOKE else 200
    for pf in PFS:
        for D in range(2, 9):
            S = build(rand_pairs(D, NB, random.Random(100 + D)), pf); ld = LD(S); res[f"{pf}|{D}"] = dict(stats(ld, S), kept=S.kept, x_tokens=len(S.xp))
            log("beh", pf, D, R(res[f"{pf}|{D}"], 2))
    sc = {pf: float(np.mean([res[f"{pf}|{D}"]["auc"] for D in (3, 4, 5)])) for pf in PFS}
    pf = "nosp" if sc["nosp"] > sc["sp"] + 0.02 else "sp"
    ex = {p: [vocab[i] for i in tok(chat("what is 3471-6305", p), add_special_tokens=False)["input_ids"]] for p in PFS}
    dump("beh", dict(model=MID, pf=E("SCAN_PF") or pf, auc_345=sc, res=res, example_tokens=ex, minus=[vocab[i] for i in MINUS.tolist()]))

# ------------------------------------------------------------------ cal
def cell_fit(cells, ccnt):
    """Per stratum k and layer: fit the cell means at the deciding digit over (x_k, y_k) with token identity (one-hot x, one-hot y),
    a step sign(y-x), a clock cos/sin(2 pi (y-x)/10) + parity, and cos/sin of period 5. Returns R^2 shares and the fitted directions."""
    D = cells.shape[0]; res = dict(r2_tokens=[], r2_tokens_step=[], r2_tokens_clock=[], r2_full=[], step_unique=[], clock_unique=[])
    bs, bc, gm = [], [], []
    for k in range(D):
        idx = (ccnt[k] >= 2).nonzero().squeeze(1); Mk = cells[k][idx] / ccnt[k][idx][:, None, None]; C = len(idx)      # [C, NL+1, d]
        x = (idx // 10); y = idx % 10; dl = (y - x).float(); g = Mk.mean(0); Mc = (Mk - g).reshape(C, -1)
        oh = lambda v: torch.nn.functional.one_hot(v, 10).float()
        add = torch.cat([torch.ones(C, 1, device=dev), oh(x), oh(y)], 1)
        step = torch.sign(dl)[:, None]; w = 2 * math.pi * dl
        clock = torch.stack([torch.cos(w / 10), torch.sin(w / 10), 1 - 2 * (dl.abs() % 2)], 1); p5 = torch.stack([torch.cos(w / 5), torch.sin(w / 5)], 1)
        sst = Mc.reshape(C, NL + 1, -1).pow(2).sum((0, 2)).clamp(min=1e-12)
        def r2(F, coef=False):
            B = torch.linalg.pinv(F.double()).float() @ Mc; rs = (Mc - F @ B).reshape(C, NL + 1, -1).pow(2).sum((0, 2))
            return (1 - rs / sst, B) if coef else 1 - rs / sst
        full = torch.cat([add, step, clock, p5], 1); rf, B = r2(full, True); na = add.shape[1]
        res["r2_tokens"].append(r2(add)); res["r2_tokens_step"].append(r2(torch.cat([add, step], 1))); res["r2_tokens_clock"].append(r2(torch.cat([add, clock], 1)))
        res["r2_full"].append(rf); res["step_unique"].append(rf - r2(torch.cat([add, clock, p5], 1))); res["clock_unique"].append(rf - r2(torch.cat([add, step, p5], 1)))
        bs.append(B[na].reshape(NL + 1, -1)); bc.append(B[na + 1:na + 4].reshape(3, NL + 1, -1)); gm.append(g)
    return {a: torch.stack(b) for a, b in res.items()}, torch.stack(bs), torch.stack(bc), torch.stack(gm)

def stage_cal():
    S = CAL; D = S.D; P = len(S.POS); pb = S.pb - S.p0
    sums = torch.zeros(2 * D, NL + 1, P, DM, device=dev); cnt = torch.zeros(2 * D, device=dev)
    cells = torch.zeros(D, 100, NL + 1, DM, device=dev) if S.DPT else None; ccnt = torch.zeros(D, 100, device=dev)
    ld = torch.zeros(S.N, device=dev)
    for i in range(0, S.N, BS):                                                   # pass 1: class means on the training pairs
        sl = slice(i, min(S.N, i + BS)); out, H = run_hs(S.ids[sl], S.POS); H = H.float(); ld[sl] = ldof(out, S.pf)
        t = S.train[sl]; idx = (~S.neg[sl]).long() * D + S.k[sl]
        sums.index_add_(0, idx[t], H[t]); cnt.index_add_(0, idx[t], torch.ones(int(t.sum()), device=dev))
        if S.DPT:
            for k in range(D):
                m = t & (S.k[sl] == k); c = S.xd[sl][m, k] * 10 + S.yd[sl][m, k]
                cells[k].index_add_(0, c, H[m][:, :, S.q[k] - S.p0]); ccnt[k].index_add_(0, c, torch.ones(int(m.sum()), device=dev))
    S.ld0 = ld; M = (sums / cnt[:, None, None, None]).view(2, D, NL + 1, P, DM); diff = M[0] - M[1]          # [D, NL+1, P, d], neg - pos
    Vall = diff.mean(0); v_b = diff[S.kb].mean(0)[:, pb]; v_ans = Vall[:, -1]
    mu_b = M[:, S.kb].mean(1)[:, :, pb]; mu_a = M.mean(1)[:, :, -1]                                           # class means [2, NL+1, d]
    sd = torch.stack([diff[k][:, S.q[k] - S.p0] for k in range(D)])                                           # plain difference at the deciding token
    save = dict(Vall=Vall.half().cpu(), v_b=v_b.cpu(), v_ans=v_ans.cpu(), mu_b=mu_b.cpu(), mu_a=mu_a.cpu(), s_plain=sd.cpu(), POS=S.POS, names=S.names, D=D, model=MID, NL=NL)
    js = dict(model=MID, D=D, pf=S.pf, names=S.names, dpt=S.DPT, kept=S.kept, n_pairs=S.n, kb=S.kb, beh=stats(ld, S),
              beh_by_k={k: stats(ld, S, S.k == k) for k in range(D)})
    if S.DPT:
        fit, bstep, bclock, gm = cell_fit(cells, ccnt)
        save.update(b_step=bstep.cpu(), b_clock=bclock.cpu(), cell_mean=gm.cpu(), s=bstep.mean(0).cpu()); js["cell_fit"] = {a: b.mean(0) for a, b in fit.items()}
        js["cell_fit_by_k"] = fit
    else: save["s"] = sd.mean(0).cpu()
    te = ~S.train; nt = int(te.sum()); proj = torch.zeros(nt, NL + 1, P, device=dev); Xb, Xa = [], []; j = 0          # pass 2: held-out projections
    for i in range(0, S.N, BS):
        sl = slice(i, min(S.N, i + BS)); t = te[sl]
        if not t.any(): continue
        _, H = run_hs(S.ids[sl][t], S.POS); H = H.float(); proj[j:j + len(H)] = (H * Vall).sum(-1); j += len(H)
        Xb.append(H[:, :, pb].half().cpu()); Xa.append(H[:, :, -1].half().cpu())
    Xb, Xa = torch.cat(Xb), torch.cat(Xa); negt, kt = S.neg[te], S.k[te]; inkb = torch.isin(kt, torch.tensor(S.kb, device=dev))
    js["auc"] = auc(proj, negt)                                                                               # [NL+1, P]
    js["auc_b_last"] = auc(proj[inkb][:, :, pb], negt[inkb]); js["auc_ans"] = auc(proj[:, :, -1], negt)
    js["auc_ld"] = auc(ld[te], negt).item()
    js["vnorm_b"] = v_b.norm(dim=-1); js["vnorm_ans"] = v_ans.norm(dim=-1)
    js["resid_norm_b"] = Xb.float().norm(dim=-1).mean(0); js["resid_norm_ans"] = Xa.float().norm(dim=-1).mean(0)
    # per-digit AUC at the deciding token along the step direction, inside one value of the token (so token identity cannot help)
    if S.DPT:
        sdir = unit(bstep.to(dev)); a_in = []
        for k in range(D):
            rows = (te & (S.k == k)).nonzero().squeeze(1); _, H = run_hs(S.ids[rows], [S.q[k]]); pr = (H[:, :, 0].float() * sdir[k]).sum(-1)      # [n, NL+1]
            aa = [auc(pr[S.yd[rows, k] == d], S.neg[rows][S.yd[rows, k] == d]) for d in range(1, 9) if min(int((S.neg[rows] & (S.yd[rows, k] == d)).sum()), int((~S.neg[rows] & (S.yd[rows, k] == d)).sum())) >= 3]
            a_in.append(torch.stack(aa).mean(0) if aa else torch.full((NL + 1,), float("nan"), device=dev))
        js["auc_step_within_token"] = torch.stack(a_in)
    torch.save(save, f"{OUT}/V.pt"); torch.save(dict(Xb=Xb, Xa=Xa, neg=negt.cpu(), k=kt.cpu(), inkb=inkb.cpu()), f"{OUT}/Xtest.pt")
    Ein = model.get_input_embeddings().weight; Eout = lm_head.weight
    torch.save(dict(E_in=Ein.half().cpu(), E_out=None if Eout is Ein else Eout.half().cpu(), probe=vocab[:2000], n=len(vocab)), f"{OUT}/E.pt")
    dump("cal", js)
    dump("cal_ld", dict(x=[r["x"] for r in S.rows], y=[r["y"] for r in S.rows], k=S.k, ld=ld, train=S.train))
    log("cal: LD", R(js["beh"], 2), "| AUC at Y's last token by layer", R(js["auc_b_last"], 2)); log("AUC at the answer position by layer", R(js["auc_ans"], 2))

# ------------------------------------------------------------------ locate / comp
def cache(S, comp=False):
    """Clean run on S. HS[n, l] = output of block l at S.POS; with comp also Z (input of o_proj = the heads' outputs) and MO (MLP output)."""
    P = len(S.POS); cd = dev if S.N * NL * P * DM * 2 * (3 if comp else 1) < 12e9 else "cpu"
    S.HS = torch.empty(S.N, NL, P, DM, dtype=torch.float16, device=cd); S.ld0 = torch.zeros(S.N, device=dev)
    if comp: S.Z = torch.empty(S.N, NL, P, NH * HD, dtype=torch.float16, device=cd); S.MO = torch.empty(S.N, NL, P, DM, dtype=torch.float16, device=cd)
    for i in range(0, S.N, BS):
        sl = slice(i, min(S.N, i + BS)); hooks = []
        if comp:
            for l in range(NL):
                def fz(m, a, l=l, sl=sl): S.Z[sl, l] = a[0][:, S.POS].to(S.Z)
                def fm(m, a, o, l=l, sl=sl): S.MO[sl, l] = o[:, S.POS].to(S.MO)
                hooks += [(oproj[l], fz, True), (layers[l].mlp, fm, False)]
        out, H = run_hs_with(S.ids[sl], S.POS, hooks); S.HS[sl] = H[:, 1:].to(S.HS); S.ld0[sl] = ldof(out, S.pf)

def stage_locate():
    S = patch_set(CAL); cache(S); G = groups(S); V = torch.load(f"{OUT}/V.pt"); res = {g: [] for g in G}; byk = {g: [] for g in G}
    kbm = torch.isin(S.k, torch.tensor(S.kb, device=dev))
    for l in range(NL):
        for g, pos in G.items():
            if not pos: res[g].append(0.0); byk[g].append([0.0] * S.D); continue
            pi = [p - S.p0 for p in pos]
            ld = LD(S, lambda sl: [h_res(l, pos, lambda h, sl=sl: part(S, S.HS, sl, l, pi))])
            res[g].append(frac(ld, S, kbm if g in ("b_last", "b_notlast") else None)); byk[g].append([frac(ld, S, S.k == k) for k in range(S.D)])
    # replace only the component along the calibrated direction (Y's last token with v_b, the answer position with v_ans)
    for name, pos, vv in (("b_last_dir", S.pb, V["v_b"]), ("last_dir", S.T - 1, V["v_ans"])):
        res[name] = []
        for l in range(NL):
            vh = unit(vv[l + 1].to(dev).float()); pi = pos - S.p0
            def fn(h, sl=None): x = h[:, 0].float(); tg = part(S, S.HS, sl, l, pi).float() @ vh; return (x + (tg - x @ vh)[:, None] * vh)[:, None]
            ld = LD(S, lambda sl: [h_res(l, [pos], lambda h, sl=sl: fn(h, sl))]); res[name].append(frac(ld, S, kbm if name == "b_last_dir" else None))
    bl = res["b_last"]; la = res["last"]; ao = res["a_op"]
    bb = res["b"]
    summ = dict(compare_layer=next((l for l in range(NL) if bb[l] >= (bb[0] + 1) / 2), None),          # first block after which Y's tokens alone carry most of the gap
                collect_layer=int(np.argmax(bl)), collect_peak=max(bl), copy_layer=next((l for l in range(NL) if la[l] >= 0.5), None), n_prompts=S.N, gap=(S.sg * (S.ld0 - S.ld0[S.partner])).mean().item() )
    dump("locate", dict(model=MID, NL=NL, groups={g: [S.names[p - S.p0] for p in pos] for g, pos in G.items()}, res=res, by_k=byk, summary=summ))
    log("locate summary", summ); [log(f"  {g:10s}", R(res[g], 2)) for g in res]

def stage_comp():
    S = patch_set(CAL, int(E("SCAN_NPC", 8 if SMOKE else 25))); cache(S, comp=True); G = groups(S); N = S.N
    gs = E("SCAN_GROUPS", "a_op,b,b_last,last").split(","); res = dict(head={g: [] for g in gs}, mlp={g: [] for g in gs}, attn={g: [] for g in gs})
    kbm = torch.isin(S.k, torch.tensor(S.kb, device=dev)); HCH = max(1, BSH // N)
    for l in range(NL):
        for g in gs:
            pos = G[g]; pi = [p - S.p0 for p in pos]; mask = kbm if g == "b_last" else None
            src = part(S, S.Z, slice(None), l, pi); fr = []                                                 # [N, |pos|, NH*HD]
            for h0 in range(0, NH, HCH):
                hh = list(range(h0, min(NH, h0 + HCH)))
                def pre(m, a):
                    x = a[0].clone()
                    for j, h in enumerate(hh): x[j * N:(j + 1) * N][:, pos, h * HD:(h + 1) * HD] = src[:, :, h * HD:(h + 1) * HD].to(x.dtype)
                    return (x,)
                ld = ldof(run(S.ids.repeat(len(hh), 1), [(oproj[l], pre, True)]), S.pf).view(len(hh), N); fr += [frac(ld[j], S, mask) for j in range(len(hh))]
            res["head"][g].append(fr)
            def prea(m, a): x = a[0].clone(); x[:, pos] = src.to(x.dtype); return (x,)
            res["attn"][g].append(frac(ldof(run(S.ids, [(oproj[l], prea, True)]), S.pf), S, mask))
            ms = part(S, S.MO, slice(None), l, pi)
            def fm(m, a, o): o = o.clone(); o[:, pos] = ms.to(o.dtype); return o
            res["mlp"][g].append(frac(ldof(run(S.ids, [(layers[l].mlp, fm, False)]), S.pf), S, mask))
        if l % 4 == 0: log("comp layer", l, {g: R(res["mlp"][g][-1], 2) for g in gs})
    top = {g: sorted(((res["head"][g][l][h], f"{l}.{h}") for l in range(NL) for h in range(NH)), reverse=True)[:10] for g in gs}
    dump("comp", dict(model=MID, NL=NL, NH=NH, n_prompts=N, res=res, top_heads=top))
    for g in gs: log("top heads", g, [(n, round(v, 2)) for v, n in top[g][:6]], "| top MLPs", sorted(((round(res["mlp"][g][l], 2), l) for l in range(NL)), reverse=True)[:5])

# ------------------------------------------------------------------ weights: V x W
def gam(m): w = m.weight.float(); return 1 + w if "gemma" in type(m).__name__.lower() else w
def ovw(l):
    """Block l's attention weights with the norm gains folded in: W_V [KV, HD, d], W_O [d, NH, HD], and each head's ||W_O W_V||_F."""
    at = layers[l].self_attn; gi = gam(layers[l].input_layernorm); go = gam(layers[l].post_attention_layernorm) if GEM else torch.ones(DM, device=dev)
    Wv = at.v_proj.weight.float().view(KV, HD, DM) * gi; Wo = at.o_proj.weight.float().view(DM, NH, HD) * go[:, None, None]
    gv = torch.einsum("khd,kgd->khg", Wv, Wv).repeat_interleave(NH // KV, 0); go_ = torch.einsum("dnh,dng->nhg", Wo, Wo)
    return Wv, Wo, (gv * go_).sum((1, 2)).clamp(min=1e-12).sqrt()
def head_scores(vb_in, va_out, s_in, vb_out):
    """V x W for every head. copy: verdict at Y's last token (input of block l) -> verdict at the answer position (output of block l).
    collect: step at the deciding digit -> verdict at Y's last token. The _z versions divide by what two random unit directions would give."""
    o = dict(copy=[], copy_z=[], collect=[], collect_z=[])
    for l in range(NL):
        Wv, Wo, fro = ovw(l); ov = lambda u: torch.einsum("dnh,nh->nd", Wo, (Wv @ u).repeat_interleave(NH // KV, 0))
        c = ov(unit(vb_in[l])) @ unit(va_out[l + 1]); k = ov(unit(s_in[l])) @ unit(vb_out[l + 1])
        o["copy"].append(c); o["copy_z"].append(c * DM / fro); o["collect"].append(k); o["collect_z"].append(k * DM / fro)
    return o
def stage_weights():
    V = torch.load(f"{OUT}/V.pt"); vb, va, s = [V[n].to(dev).float() for n in ("v_b", "v_ans", "s")]
    Wu = lm_head.weight.float(); d1 = [tok(str(d), add_special_tokens=False)["input_ids"][-1] for d in range(10)]
    vld = unit(gam(base.norm) * (Wu[MINUS].mean(0) - Wu[d1].mean(0)))                                    # residual direction that raises "-" against the digits
    res = dict(copy=[], copy_z=[], copy_raw=[], collect=[], collect_z=[], carry_b_z=[], carry_ans_z=[], ov_fro=[],
               mlp_write_s=[], mlp_write_vb=[], mlp_write_vans=[], mlp_write_minus=[], mlp_read_s=[], mlp_read_vb=[], mlp_read_vans=[],
               cos_vans_minus=[F.item() for F in (unit(va) @ vld)], cos_vb_vans=[F.item() for F in (unit(vb) * unit(va)).sum(-1)])
    for l in range(NL):
        at = layers[l].self_attn; gi = gam(layers[l].input_layernorm); go = gam(layers[l].post_attention_layernorm) if GEM else torch.ones(DM, device=dev)
        Wv = at.v_proj.weight.float().view(KV, HD, DM) * gi; Wo = at.o_proj.weight.float().view(DM, NH, HD) * go[:, None, None]
        def ov(u): t = (Wv @ u).repeat_interleave(NH // KV, 0); return torch.einsum("dnh,nh->nd", Wo, t)      # [NH, d]: each head's output for input u
        gv = torch.einsum("khd,kgd->khg", Wv, Wv).repeat_interleave(NH // KV, 0); go_ = torch.einsum("dnh,dng->nhg", Wo, Wo)
        fro = (gv * go_).sum((1, 2)).clamp(min=1e-12).sqrt(); z = lambda sc: sc * DM / fro                    # a random pair of unit directions gives |score| ~ fro / d
        ob = ov(unit(vb[l])); os_ = ov(unit(s[l])); oa = ov(unit(va[l]))
        c = ob @ unit(va[l + 1]); res["copy"].append(c); res["copy_z"].append(z(c)); res["copy_raw"].append(ob @ va[l + 1])
        k = os_ @ unit(vb[l + 1]); res["collect"].append(k); res["collect_z"].append(z(k))
        res["carry_b_z"].append(z(ob @ unit(vb[l + 1]))); res["carry_ans_z"].append(z(oa @ unit(va[l + 1]))); res["ov_fro"].append(fro)
        mlp = layers[l].mlp; g2 = gam(layers[l].pre_feedforward_layernorm if GEM else layers[l].post_attention_layernorm)
        g3 = gam(layers[l].post_feedforward_layernorm) if GEM else torch.ones(DM, device=dev)
        Wd = mlp.down_proj.weight.float() * g3[:, None]; Wg = mlp.gate_proj.weight.float() * g2; Wp = mlp.up_proj.weight.float() * g2
        wr = lambda t: ((unit(t) @ Wd).norm() * math.sqrt(DM) / Wd.norm()).item()                             # 1 = what a random direction gets
        rd = lambda u: (((Wg @ unit(u)).norm() / Wg.norm() + (Wp @ unit(u)).norm() / Wp.norm()) * math.sqrt(DM) / 2).item()
        res["mlp_write_s"].append(wr(s[l + 1])); res["mlp_write_vb"].append(wr(vb[l + 1])); res["mlp_write_vans"].append(wr(va[l + 1])); res["mlp_write_minus"].append(wr(vld))
        res["mlp_read_s"].append(rd(s[l])); res["mlp_read_vb"].append(rd(vb[l])); res["mlp_read_vans"].append(rd(va[l]))
    top = lambda key: sorted(((res[key][l][h].item(), f"{l}.{h}") for l in range(NL) for h in range(NH)), reverse=True)[:10]
    dump("weights", dict(model=MID, NL=NL, NH=NH, res=res, top={k: top(k) for k in ("copy", "copy_z", "copy_raw", "collect", "collect_z")}))
    for k in ("copy_z", "copy_raw", "collect_z"): log("weights top", k, [(n, round(v, 2)) for v, n in top(k)[:8]])

# ------------------------------------------------------------------ sig
def stage_sig():
    S0 = CAL; D0 = S0.D; res = {}
    # (a) attention patterns: place matching (Y's token j -> X's token j, or the token after it), collect (Y's last token -> the deciding token), bus (answer -> Y's last)
    att = {}
    for D in ([D0 - 1, D0, D0 + 1] if S0.DPT else [D0]):
        rng = random.Random(50 + D); S = build([same_k(D, k, rng) for k in range(D) for _ in range(6 if SMOKE else 25)], S0.pf)
        if len(S.xp) != len(S.yp): continue
        nt = len(S.xp); acc = {n: torch.zeros(NL, NH, device=dev) for n in ("same", "next", "other", "bus", "ans_to_x", "ans_to_y", "collect", "collect_other")}; ncol = 0
        for i in range(0, S.N, 50):
            sl = slice(i, min(S.N, i + 50)); A = torch.stack(run(S.ids[sl], attn=True).attentions, 1).float(); B = A.shape[0]      # [B, NL, NH, T, T]
            for j in range(nt):
                acc["same"] += A[:, :, :, S.yp[j], S.xp[j]].sum(0) / nt; acc["next"] += A[:, :, :, S.yp[j], S.xp[j] + 1].sum(0) / nt
                oth = [S.xp[i2] for i2 in range(nt) if i2 != j and S.xp[i2] != S.xp[j] + 1]
                if oth: acc["other"] += A[:, :, :, S.yp[j], oth].mean(-1).sum(0) / nt
            acc["bus"] += A[:, :, :, S.T - 1, S.yp[-1]].sum(0); acc["ans_to_x"] += A[:, :, :, S.T - 1, S.xp].sum(-1).sum(0); acc["ans_to_y"] += A[:, :, :, S.T - 1, S.yp].sum(-1).sum(0)
            kk = S.k[sl]
            for b in range(B):
                q = S.yp[S.ypl[int(kk[b])]]
                if q != S.yp[-1]:
                    acc["collect"] += A[b, :, :, S.yp[-1], q]; o2 = [p for p in S.yp[:-1] if p != q]; ncol += 1
                    if o2: acc["collect_other"] += A[b, :, :, S.yp[-1], o2].mean(-1)
        for n in acc: acc[n] /= (max(ncol, 1) if n.startswith("collect") else S.N)
        att[D] = acc
    if att:
        mn = lambda n: torch.stack([a[n] for a in att.values()]).min(0).values                              # must hold at every length
        res["attention"] = {n: mn(n) for n in ("same", "next", "other", "bus", "ans_to_x", "ans_to_y", "collect", "collect_other")}
        res["attention_lengths"] = list(att); tp = lambda t: sorted(((t[l][h].item(), f"{l}.{h}") for l in range(NL) for h in range(NH)), reverse=True)[:8]
        res["top"] = dict(place=tp(mn("same") + mn("next")), bus=tp(mn("bus")), collect=tp(mn("collect")))
        for n, v in res["top"].items(): log("attention top", n, [(a, round(b, 2)) for b, a in v[:6]])
    # (b) step vs clock: remove directions at the deciding token, in every layer, on held-out prompts
    V = torch.load(f"{OUT}/V.pt")
    if S0.DPT and "b_step" in V:
        bst, bcl, gm = V["b_step"].to(dev), V["b_clock"].to(dev), V["cell_mean"].to(dev); S = patch_set(S0, 20 if SMOKE else 100); ld0 = LD(S); abl = {}
        gen = torch.Generator(device="cpu").manual_seed(0)
        def dirs(kind, k, l):
            if kind == "step": U = bst[k, l + 1][None]
            elif kind == "clock": U = bcl[k, :, l + 1]
            else: U = torch.randn(3 if kind == "rand3" else 1, DM, generator=gen).to(dev)
            return torch.linalg.qr(U.T.float())[0].T
        for kind in ("step", "clock", "rand1", "rand3"):
            abl[kind] = []
            for k in range(D0):
                rows = (S.k == k).nonzero().squeeze(1); Us = [dirs(kind, k, l) for l in range(NL)]; hooks = []
                for l in range(NL):
                    hooks.append(h_res(l, [S.q[k]], lambda h, l=l: (h[:, 0].float() - ((h[:, 0].float() - gm[k, l + 1]) @ Us[l].T) @ Us[l])[:, None]))
                ld = ldof(run(S.ids[rows], hooks), S.pf); ng = S.neg[rows]
                abl[kind].append(((ld[ng].mean() - ld[~ng].mean()) / (ld0[rows][ng].mean() - ld0[rows][~ng].mean())).item())
            log("gap left after removing", kind, "at the deciding digit, by place:", R(abl[kind], 2))
        res["ablate_gap_left"] = abl
    # (c) first differing place wins: LD ~ sign x deciding place, against LD ~ sum of local comparisons
    c = load("cal_ld")
    if c:
        xs, ys, ks, ld = c["x"], c["y"], np.array(c["k"]), np.array(c["ld"]); n = len(xs)
        loc = np.array([[np.sign(int(str(ys[i])[j]) - int(str(xs[i])[j])) for j in range(D0)] for i in range(n)], dtype=float)
        lab = np.array([1.0 if xs[i] < ys[i] else -1.0 for i in range(n)]); lex = np.stack([lab * (ks == j) for j in range(D0)], 1)
        late = np.stack([loc[:, j] * (ks < j) for j in range(D0)], 1)
        def fit(F):
            F = np.concatenate([np.ones((n, 1)), F], 1); B, *_ = np.linalg.lstsq(F, ld, rcond=None); return 1 - ((ld - F @ B) ** 2).sum() / ((ld - ld.mean()) ** 2).sum(), B
        r_lex, b_lex = fit(lex); r_sum, b_sum = fit(loc); r_both, b_both = fit(np.concatenate([lex, late], 1))
        res["gating"] = dict(r2_sign_x_place=r_lex, r2_sum_of_local=r_sum, r2_with_later_places=r_both, coef_deciding=b_both[1:1 + D0].tolist(), coef_later_places=b_both[1 + D0:].tolist())
        log("gating", R(res["gating"], 3))
    dump("sig", dict(model=MID, NL=NL, NH=NH, **res))

# ------------------------------------------------------------------ transplant
def stage_transplant():
    S0 = CAL; V = torch.load(f"{OUT}/V.pt"); loc = load("locate")
    if loc: bl = loc["res"]["b_last"]; li = max(l for l in range(NL) if bl[l] >= 0.8 * max(bl))      # last block whose output still holds the verdict on Y's last token
    else: li = NL // 2
    vh = unit(V["v_b"][li + 1].to(dev).float()); pm = (V["mu_b"][:, li + 1].to(dev).float() @ vh); mid = pm.mean(); gen = torch.Generator().manual_seed(1)
    rh = unit(torch.randn(DM, generator=gen).to(dev)); out = {}
    for D in sorted({S0.D, S0.D + 2, S0.D + 3}):
        rng = random.Random(900 + D); S = build(rand_pairs(D, 60 if SMOKE else 300, rng, mind=10 ** (D - 1)), S0.pf, ans=lambda x, y: str(x - y))
        res = {}
        for name, tgt, dr in (("none", None, None), ("push_neg_x1", mid + (pm[0] - mid), vh), ("push_neg_x2", mid + 2 * (pm[0] - mid), vh),
                              ("push_pos_x1", mid + (pm[1] - mid), vh), ("push_pos_x2", mid + 2 * (pm[1] - mid), vh), ("random_x2", mid + 2 * (pm[0] - mid), rh)):
            for cls, lo in (("neg", 0), ("pos", S.n)):
                rows = S.rows[lo:lo + S.n]; ids = torch.tensor([r["ids"] for r in rows], device=dev); r0 = rows[0]; pb = r0["yp"][-1]; dg, sg = list(r0["dig"]), list(r0["sign"])
                hooks = [] if tgt is None else [h_res(li, [pb], lambda h: (h[:, 0].float() + (tgt - h[:, 0].float() @ vh)[:, None] * dr)[:, None])]
                okd, oks, ex = [], [], []
                for i in range(0, len(ids), 200):
                    hsn = run(ids[i:i + 200], hooks).last_hidden_state
                    pr = lm_head(hsn[:, [t - 1 for t in dg + sg]]).argmax(-1); tg_ = ids[i:i + 200][:, dg + sg]; ok = pr == tg_
                    okd.append(ok[:, :len(dg)].float()); oks.append(ok[:, len(dg):].float()); ex.append(ok[:, :len(dg)].all(1).float())
                okd = torch.cat(okd); res[f"{name}|{cls}"] = dict(digit_acc=okd.mean().item(), by_token=okd.mean(0), all_digits=torch.cat(ex).mean().item(),
                                                               sign_acc=torch.cat(oks).mean().item() if sg else None, n=len(ids), answer_tokens=len(dg))
            log(f"transplant D={D} {name:12s} digits neg/pos", round(res[f'{name}|neg']['digit_acc'], 3), round(res[f'{name}|pos']['digit_acc'], 3), "kept", round(S.kept, 2))
        out[D] = res
    dump("transplant", dict(model=MID, layer_output=li, proj_mean_neg=pm[0].item(), proj_mean_pos=pm[1].item(), res=out))

# ------------------------------------------------------------------ transfer
def stage_transfer():
    REF = E("REF"); Vr = torch.load(f"{REF}/V.pt"); Er = torch.load(f"{REF}/E.pt"); Vt = torch.load(f"{OUT}/V.pt"); X = torch.load(f"{OUT}/Xtest.pt")
    same_vocab = Er["probe"] == vocab[:2000] and abs(Er["n"] - len(vocab)) < 500; nv = min(Er["n"], len(vocab)); log("transfer from", Vr["model"], "| same vocabulary:", same_vocab)
    if not same_vocab: dump("transfer", dict(model=MID, ref=Vr["model"], same_vocab=False)); return
    Lr = Vr["NL"]; neg = X["neg"].to(dev); inkb = X["inkb"].to(dev); Xb = X["Xb"].to(dev).float(); Xa = X["Xa"].to(dev).float(); res = dict(model=MID, ref=Vr["model"], same_vocab=True, maps={})
    lmap = [min(Lr, round(l * Lr / NL)) for l in range(NL + 1)]
    own = dict(b=auc((Xb[inkb] * Vt["v_b"].to(dev)).sum(-1), neg[inkb]), ans=auc((Xa * Vt["v_ans"].to(dev)).sum(-1), neg)); res["auc_own"] = own; res["layer_map"] = lmap
    Et_in = model.get_input_embeddings().weight.float(); Et_out = lm_head.weight.float(); gen = torch.Generator().manual_seed(0)
    def fit(A, B, kind):
        A = A[:nv].to(dev).float(); B = B[:nv]; A = A - A.mean(0); B = B - B.mean(0)
        if kind == "lstsq": return torch.linalg.solve(A.T @ A + 1e-3 * (A.T @ A).diagonal().mean() * torch.eye(A.shape[1], device=dev), A.T @ B)      # [d_ref, d_tgt]
        U, _, Vh = torch.linalg.svd(A.T @ B, full_matrices=False); return U @ Vh                                                                        # orthogonal Procrustes
    cands = {"in_lstsq": (Er["E_in"], Et_in, "lstsq"), "in_procrustes": (Er["E_in"], Et_in, "proc"),
             "out_lstsq": (Er["E_out"] if Er["E_out"] is not None else Er["E_in"], Et_out, "lstsq"),
             "shuffled_control": (Er["E_in"][:nv][torch.randperm(nv, generator=gen)], Et_in, "lstsq")}
    rl = json.load(open(f"{REF}/locate.json"))["summary"]; rc, rk = rl["copy_layer"], rl["collect_layer"]; res["ref_copy_layer"] = rc; res["ref_collect_layer"] = rk
    S = patch_set(CAL); cache(S); loc = load("locate"); kbm = torch.isin(S.k, torch.tensor(S.kb, device=dev))
    for name, (A, B, kind) in cands.items():
        Rm = fit(A, B, kind); r = {}
        for which, Vref, Vown, Xt, msk in (("b", Vr["v_b"], Vt["v_b"], Xb, inkb), ("ans", Vr["v_ans"], Vt["v_ans"], Xa, None)):
            Vp = Vref.to(dev).float() @ Rm                                                            # [Lr+1, d_tgt]
            xt = Xt if msk is None else Xt[msk]; y = neg if msk is None else neg[msk]
            pr = torch.einsum("nld,rd->nlr", xt, Vp); A2 = auc(pr.reshape(len(xt), -1), y).view(NL + 1, Lr + 1)      # target layer x reference layer
            r[which] = dict(auc_mapped=[A2[l, lmap[l]].item() for l in range(NL + 1)], auc_best=A2.max(1).values, best_ref_layer=A2.argmax(1),
                            cos_mapped=[(unit(Vp[lmap[l]]) @ unit(Vown[l].to(dev).float())).item() for l in range(NL + 1)],
                            cos_best=(unit(Vown.to(dev).float()) @ unit(Vp).T).max(1).values)
        # causal: swap only the component along the carried direction at Y's last token, at each layer
        st = []
        for l in range(NL):
            vh = unit(Vr["v_b"][lmap[l + 1]].to(dev).float() @ Rm); pi = S.pb - S.p0
            def fn(h, sl): x = h[:, 0].float(); tg = part(S, S.HS, sl, l, pi).float() @ vh; return (x + (tg - x @ vh)[:, None] * vh)[:, None]
            st.append(frac(LD(S, lambda sl: [h_res(l, [S.pb], lambda h, sl=sl: fn(h, sl))]), S, kbm))
        r["swap_b_last_dir"] = st
        # V' x W: the head scores of stage weights with the carried directions, so with no prompt run on this model
        vbp, vap, sp_ = [Vr[n].to(dev).float() @ Rm for n in ("v_b", "v_ans", "s")]; ix = torch.tensor(lmap, device=dev)
        r["heads_mapped"] = head_scores(vbp[ix], vap[ix], sp_[ix], vbp[ix])                             # reference layer chosen by relative depth
        ex = lambda v: v[None].expand(NL + 1, -1)
        r["heads_fixed"] = head_scores(ex(vbp[rc]), ex(vap[rc + 1]), ex(sp_[rk]), ex(vbp[rk + 1]))        # one pair of directions (the reference's copy / collect block) tried on every block
        res["maps"][name] = r
        log("transfer", name, "| AUC at Y's last (mapped layer)", R(r["b"]["auc_mapped"], 2), "| swap", R(st, 2))
    if loc: res["own_swap_b_last_dir"] = loc["res"]["b_last_dir"]
    dump("transfer", res)

if any(s in STAGES for s in ("cal", "locate", "comp", "sig", "transplant", "transfer")) and "beh" in STAGES: stage_beh(); STAGES = [s for s in STAGES if s != "beh"]
if any(s in STAGES for s in ("cal", "locate", "comp", "sig", "transplant", "transfer")): CAL = cal_set()
for st in STAGES:
    t = time.time(); log("=== stage", st); globals()["stage_" + st](); log(f"=== {st} done in {(time.time() - t) / 60:.1f} min")
log("ALL DONE")
