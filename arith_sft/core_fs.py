"""Job 1: weight structure and function of the 190 arithmetic LoRAs (no training).

Main metric: answer loss (sign + digit + "." tokens, teacher-forced after the "The answer is " prefill). Format
(prefill-token) loss and off-task drift are reported separately: format is not part of the functional update.

A1  weight structure. Each LoRA's update splits into a window part s*B*A0 (A0 = its exact init, regenerated from the
    seed) and a feature part s*B*dA (dA = A - A0). Gram matrices of window-window, window-feature, feature-feature
    (total, saved per module). Core estimates per module:
      M190 = plain mean; Wm = mean window part; Fbar = mean feature part;
      INV  = sketch-inverted window part + Fbar, where G = (sum B_i A0_i)(sum A0_i^T A0_i + ridge)^-1, rescaled so
             that it equals Wm if sum A0^T A0 were isotropic.
    10-fold held-out test: cos^2(B_j, G_(-fold) A0_j^T) per LoRA and module (how much of B_j one shared linear map
    explains). Spectra and top-64 SVDs of the four estimates.
A2  function pass over all 190 + base on 900 questions (val 500 + 25 per level of test): loss by token kind and
    exact match per question, fixed-token log-probs at every trained position, final hidden states at answer
    positions (functional Gram, PCA of seed-to-seed variation fitted on the first 24 LoRAs), off-task drift.
A4  functional tests of core estimates: M190 / INV / Wm / Fbar at scales; rank truncations of M190 (plain SVD,
    activation-weighted, drop-top-k); synthetic LoRAs for 8 seeds; pair noise on top of M190 (by sign, size, module
    type, layer band); integrated gradients module x token kind along the scale path of M190.

Also: cross-check of the pure-torch forward against transformers, and teacher-forced exact vs greedy decoding.
Usage: python core_fs.py ADAPTER_DIR N OUT [--quick] [--weights PATH] [--hfcheck]
Writes OUT/..., uploads OUT to HF core_fs/ (not in --quick). Saves dense M190 / INV to OUT/../core_fs_dense.pt for job 2.
"""
import os, sys, json, re, time, math
import numpy as np
import torch
from fslib import Base, Data, score, summary, fixed_token_ids, regen_A0, load_adapters, Offtask, KINDS, ORDER

args = [a for a in sys.argv[1:] if not a.startswith("--")]
D, N, OUT = args[0], int(args[1]), args[2]
QUICK = "--quick" in sys.argv
WPATH = sys.argv[sys.argv.index("--weights") + 1] if "--weights" in sys.argv else None
HFCHECK = ("--hfcheck" in sys.argv) or not QUICK
REPO = "mild-rgb/qwen2.5-0.5b-arith-lora"
DATA = "/content/arith_sft" if os.path.exists("/content/arith_sft") else os.path.dirname(os.path.abspath(__file__))
os.makedirs(OUT, exist_ok=True)
dev = "cuda" if torch.cuda.is_available() and (not QUICK or os.environ.get("QUICK_GPU")) else "cpu"
torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
logf = open(f"{OUT}/log.txt", "a")
def log(*a):
    s = " ".join(str(x) for x in a); print(s, flush=True); logf.write(s + "\n"); logf.flush()
T0 = time.time(); R = {"N": N, "quick": QUICK}
def save_json(): json.dump(R, open(f"{OUT}/results.json", "w"), indent=1, default=float)
def upload(msg):
    if QUICK: return
    from huggingface_hub import HfApi
    for k in range(5):
        try:
            HfApi().upload_folder(folder_path=OUT, path_in_repo="core_fs", repo_id=REPO, commit_message=msg); log(f"uploaded: {msg}"); return
        except Exception as e:
            log(f"upload failed ({k}): {e!r}"[:300]); time.sleep(60 * (k + 1))

# ================================================================ setup
from transformers import AutoTokenizer
MID = os.environ.get("CORE_MID_PATH", "Qwen/Qwen2.5-0.5B-Instruct")   # a local copy can be given for tests
tok = AutoTokenizer.from_pretrained(MID)
if WPATH is None:
    from huggingface_hub import hf_hub_download
    WPATH = hf_hub_download(MID, "model.safetensors")
base = Base(WPATH, dev)
load = lambda name: [json.loads(l) for l in open(f"{DATA}/{name}.jsonl")]
val, test = load("val"), load("test")
NV, NT = (30, 2) if QUICK else (500, 25)
tsel = []
for lv in sorted({r["level"] for r in test}):
    tsel += [r for r in test if r["level"] == lv][:NT]
rows = val[:NV] + tsel
VAL, TEST = torch.arange(len(rows)) < NV, torch.arange(len(rows)) >= NV
data = Data(tok, rows, dev, bs=50)
fixed = fixed_token_ids(tok)
off = Offtask(tok, base)
log(f"device {dev} | {len(rows)} questions ({NV} val + {len(tsel)} test) | {data.npos} trained positions | N {N}")

ads, s = load_adapters(D, list(range(N)))
rx = re.compile(r"base_model\.model\.(.*)\.lora_A\.weight$")
mods = [m for m in ORDER if f"base_model.model.{m}.lora_A.weight" in ads[0]]
assert len(mods) == 168
shapes = {m: (tuple(ads[0][f"base_model.model.{m}.lora_A.weight"].shape), ads[0][f"base_model.model.{m}.lora_B.weight"].shape[0]) for m in mods}
RK = shapes[mods[0]][0][0]
Acat = {m: torch.cat([a[f"base_model.model.{m}.lora_A.weight"] for a in ads]).float().to(dev) for m in mods}     # [N r, in]
Bcat = {m: (torch.cat([a[f"base_model.model.{m}.lora_B.weight"] for a in ads], 1).float() * s).to(dev) for m in mods}  # [out, N r]
del ads
t = time.time()
A0s = [regen_A0(k, shapes) for k in range(N)]
A0cat = {m: torch.cat([A0s[k][m] for k in range(N)]) for m in mods}                                        # CPU [N r, in]
del A0s
log(f"loaded adapters, regenerated A0 in {time.time() - t:.0f}s")
cols = lambda i: slice(i * RK, (i + 1) * RK)
def lora_spec(i, mlist=None):
    return {m: [("lr", Acat[m][cols(i)], Bcat[m][:, cols(i)])] for m in (mlist or mods)}
typ = lambda m: m.split(".")[-1]; lay = lambda m: int(m.split(".")[2])

# ================================================================ A1: weight structure
log("A1: weight structure")
FOLDS = 4 if QUICK else 10
SYN = list(range(2 if QUICK else 8))
fold_of = np.arange(N) % FOLDS
Kww, Kwf, Kff = (np.zeros((len(mods), N, N), np.float32) for _ in range(3))
cos2 = np.zeros((N, len(mods)), np.float32)
a0corr = np.zeros(len(mods)); M190, INV, Wm, Fbar = {}, {}, {}, {}
synP = {j: {} for j in SYN}
spectra = {e: {} for e in ("M190", "INV", "Wm", "Fbar")}; svd64 = {e: {} for e in spectra}; U64 = {}
RIDGE = {896: 0.01, 4864: 0.1}
def blocksum(AA, BB): return (AA * BB).view(N, RK, N, RK).sum((1, 3)).cpu().numpy()
for j, m in enumerate(mods):
    A = Acat[m].double(); A0 = A0cat[m].to(dev).double(); dA = A - A0; B = Bcat[m].double()
    din = A.shape[1]
    a0corr[j] = min(float(torch.corrcoef(torch.stack([A[cols(i)].flatten(), A0[cols(i)].flatten()]))[0, 1]) for i in range(N))
    BB = B.T @ B
    Kww[j] = blocksum(A0 @ A0.T, BB); Kwf[j] = blocksum(A0 @ dA.T, BB); Kff[j] = blocksum(dA @ dA.T, BB)
    SB = B @ A0; SF = B @ dA; SA = A0.T @ A0; mu = float(SA.trace()) / din
    eye = torch.eye(din, device=dev, dtype=torch.float64); rho = RIDGE.get(din, 0.05) * mu
    G = torch.linalg.solve(SA + rho * eye, SB.T).T
    M190[m] = ((SB + SF) / N).float(); Wm[m] = (SB / N).float(); Fbar[m] = (SF / N).float()
    INV[m] = (G * (mu / N) + SF / N).float()
    for f in range(FOLDS):
        idx = np.where(fold_of == f)[0]; cf = torch.cat([torch.arange(i * RK, (i + 1) * RK) for i in idx]).to(dev)
        Gf = torch.linalg.solve(SA - A0[cf].T @ A0[cf] + rho * eye, (SB - B[:, cf] @ A0[cf]).T).T
        for i in idx:
            P = Gf @ A0[cols(i)].T; Bi = B[:, cols(i)]
            cos2[i, j] = float((Bi * P).sum() ** 2 / ((Bi ** 2).sum() * (P ** 2).sum()))
            if i in SYN:                       # synthetic window part: G_(-fold) A0_i^T A0_i, scaled to the real window norm
                c = float((Bi @ A0[cols(i)]).norm() / (P @ A0[cols(i)]).norm())
                synP[i][m] = (P * c).float()
    for e, X in (("M190", M190[m]), ("INV", INV[m]), ("Wm", Wm[m]), ("Fbar", Fbar[m])):
        U, S_, Vh = torch.linalg.svd(X, full_matrices=False)
        spectra[e][m] = S_.cpu().numpy(); svd64[e][m] = (U[:, :64].half().cpu(), S_[:64].cpu(), Vh[:64].half().cpu())
        if e == "M190": U64[m] = (U[:, :64].contiguous(), S_[:64].contiguous(), Vh[:64].contiguous())     # fp32, kept on GPU
    Wm[m] = Wm[m].cpu(); Fbar[m] = Fbar[m].cpu()           # free GPU; brought back when scored
    del A, A0, dA, B, BB, SB, SF, SA, G
K = (Kww + Kwf + Kwf.transpose(0, 2, 1) + Kff).astype(np.float64).sum(0)
R["a1"] = {"a0_corr_min": float(a0corr.min()), "a0_corr_min_by_type": {t: float(min(a0corr[j] for j, m in enumerate(mods) if typ(m) == t))
                                                                        for t in sorted({typ(m) for m in mods})}}
if a0corr.min() < 0.95: log(f"WARNING: regenerated A0 does not match trained A (min corr {a0corr.min():.3f}); window analysis unreliable")
if os.path.exists(f"{D}/gram.npz"):
    K0 = np.load(f"{D}/gram.npz")["K"][:N, :N]; R["a1"]["gram_vs_train_many_rel_err"] = float(np.abs(K - K0).max() / np.abs(K0).max())
def offm(X): n = len(X); return float((X.sum() - np.trace(X)) / (n * (n - 1)))
by = {}
for t in sorted({typ(m) for m in mods}):
    J = [j for j, m in enumerate(mods) if typ(m) == t]
    ww, wf, ff = Kww[J].sum(0), Kwf[J].sum(0), Kff[J].sum(0); tot = ww + wf + wf.T + ff
    E, S = float(np.diag(tot).mean()), offm(tot)
    by[t] = {"shared_share": S / E, "S_from_ww": offm(ww) / S, "S_from_wf": (offm(wf) + offm(wf.T)) / S, "S_from_ff": offm(ff) / S,
             "E_from_ff": float(np.diag(ff).mean()) / E, "window_only_share": offm(ww) / float(np.diag(ww).mean()),
             "feature_only_share": offm(ff) / float(np.diag(ff).mean()), "heldout_cos2": float(cos2[:, J].mean())}
R["a1"]["by_type"] = by
R["a1"]["heldout_cos2_mean"] = float(cos2.mean())
def cosd(X, Y): return float(sum((X[m].to(dev) * Y[m].to(dev)).sum() for m in mods) / math.sqrt(
    sum((X[m].to(dev) ** 2).sum() for m in mods) * sum((Y[m].to(dev) ** 2).sum() for m in mods)))
R["a1"]["cos"] = {"M190|INV": cosd(M190, INV), "M190|Wm": cosd(M190, Wm), "M190|Fbar": cosd(M190, Fbar), "Wm|Fbar": cosd(Wm, Fbar)}
R["a1"]["norm2"] = {e: float(sum((X[m].to(dev) ** 2).sum() for m in mods)) for e, X in (("M190", M190), ("INV", INV), ("Wm", Wm), ("Fbar", Fbar))}
for t, v in by.items():
    log(f"  {t:9s} shared {v['shared_share']:.4f} | S from ww {v['S_from_ww']:.2f} wf {v['S_from_wf']:.2f} ff {v['S_from_ff']:.2f} | "
        f"window-only share {v['window_only_share']:.4f} feature-only {v['feature_only_share']:.3f} | held-out cos2 {v['heldout_cos2']:.3f}")
log(f"  A0 corr min {a0corr.min():.4f} | cos {R['a1']['cos']} | {time.time() - T0:.0f}s")
np.savez(f"{OUT}/grams_split.npz", ww=Kww, wf=Kwf, ff=Kff, mods=np.array(mods))
np.save(f"{OUT}/heldout_cos2.npy", cos2)
np.savez(f"{OUT}/spectra.npz", **{f"{e}|{m}": v for e in spectra for m, v in spectra[e].items()})
np.savez(f"{OUT}/svd64.npz", **{f"{e}|{m}|{k}": t_.numpy() for e in svd64 for m in mods for k, t_ in zip("USV", svd64[e][m])})
save_json()

# ================================================================ HF cross-check + teacher-forced vs greedy
if HFCHECK:
    log("cross-check against transformers")
    from transformers import AutoModelForCausalLM
    hf = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).to(dev).eval()
    W0 = {m: hf.get_submodule(m).weight.data.clone() for m in mods}
    def hf_set(delta):
        for m in mods:
            w = hf.get_submodule(m).weight.data; w.copy_(W0[m])
            if delta is not None: w.add_(delta[m].to(dev))
    b = data.batches[0]; chk = {}
    for name, delta, spec in (("base", None, None), ("lora0", {m: Bcat[m][:, cols(0)] @ Acat[m][cols(0)] for m in mods}, lora_spec(0))):
        hf_set(delta)
        with torch.no_grad():
            lh = hf(input_ids=b["ids"], attention_mask=b["att"]).logits[b["pb"], b["pt"]].float().log_softmax(-1)
            lp = (base.forward(b["ids"], b["att"], spec)[b["pb"], b["pt"]] @ base.emb.T).float().log_softmax(-1)
        chk[name] = float((lh.gather(1, b["tgt"][:, None]) - lp.gather(1, b["tgt"][:, None])).abs().max())
    R["hf_check_max_abs_logprob_diff"] = chk; log(f"  max |logprob diff| pure vs HF: {chk}")
    def parse(x):
        mm = re.search(r"-?\d[\d,]*", x); return int(mm.group().replace(",", "")) if mm else None
    vrows = rows[:NV]; tok.padding_side = "left"; gr = {}
    for name, delta in (("base", None), ("lora0", {m: Bcat[m][:, cols(0)] @ Acat[m][cols(0)] for m in mods}), ("M190", M190)):
        hf_set(delta); res = {}
        for rp in (1.0, 1.1):
            ok = []
            for i in range(0, len(vrows), 250):
                ch = vrows[i:i + 250]
                enc = tok([f"<|im_start|>user\n{r['messages'][0]['content']}<|im_end|>\n<|im_start|>assistant\nThe answer is " for r in ch],
                          return_tensors="pt", padding=True, add_special_tokens=False).to(dev)
                with torch.no_grad():
                    g = hf.generate(**enc, max_new_tokens=10, do_sample=False, pad_token_id=tok.pad_token_id, repetition_penalty=rp)
                ok += [parse(tok.decode(x[enc.input_ids.shape[1]:], skip_special_tokens=True)) == r["ans"] for r, x in zip(ch, g)]
            res[rp] = torch.tensor(ok)
        spec = None if name == "base" else lora_spec(0) if name == "lora0" else {m: [("dense", M190[m])] for m in mods}
        tf = score(base, data, spec)["exact"][:NV]
        gr[name] = {"greedy_rp1.0": float(res[1.0].float().mean()), "greedy_rp1.1": float(res[1.1].float().mean()),
                    "teacher_forced_exact": float(tf.float().mean()), "agree_tf_vs_greedy_rp1.0": float((tf == res[1.0]).float().mean())}
        log(f"  {name}: {gr[name]}")
    R["greedy_check"] = gr
    del hf, W0; tok.padding_side = "right"
    if dev == "cuda": torch.cuda.empty_cache()
    save_json()

# ================================================================ A2: function pass
log("A2: function pass")
base.collect = {}
sb = score(base, data, None, fixed=fixed, keep_hidden=True)
C = {k: v.cpu() for k, v in base.collect.items()}; base.collect = None
ans_pos = ((data.kind_all >= 1) & (data.kind_all <= 3))
h0 = sb["hidden"][ans_pos]
NLL = np.zeros((N + 1, data.n, 5), np.float32); EX = np.zeros((N + 1, data.n), bool)
FX = torch.zeros((N + 1, data.npos, len(fixed) + 1), dtype=torch.float16)
NLL[0], EX[0], FX[0] = sb["nll"].numpy(), sb["exact"].numpy(), sb["fixed"]
DH = torch.zeros((N, int(ans_pos.sum()), 896), dtype=torch.float16)
DRIFT = []; R["base"] = {"all": summary(sb), "val": summary(sb, VAL), "test": summary(sb, TEST), "drift": off.drift(None)}
t = time.time()
for i in range(N):
    o = score(base, data, lora_spec(i), fixed=fixed, keep_hidden=True)
    NLL[i + 1], EX[i + 1], FX[i + 1] = o["nll"].numpy(), o["exact"].numpy(), o["fixed"]
    DH[i] = (o["hidden"][ans_pos].float() - h0.float()).half()
    DRIFT.append(off.drift(lora_spec(i)))
    if i % 20 == 0: log(f"  lora {i}: answer nll {summary(o)['answer']:.3f} exact {summary(o)['exact']:.3f} | {time.time() - t:.0f}s")
# functional Gram and PCA of seed-to-seed variation
Dg = DH.to(dev).float().reshape(N, -1)
GF = (Dg @ Dg.T).double().cpu().numpy()
n24 = min(24, N); X24 = DH[:n24].to(dev).float(); mean24 = X24.mean(0)
Cv = sum(((X24[i] - mean24).T @ (X24[i] - mean24)) for i in range(n24))
ev, V = torch.linalg.eigh(Cv.double()); V = V.flip(1)[:, :64].float(); ev = ev.flip(0)
PROJ = torch.stack([((DH[i].to(dev).float() - mean24) @ V).half().cpu() for i in range(N)])
del Dg, X24
R["a2"] = {"function_shared_share": offm(GF) / float(np.diag(GF).mean()),
           "seed_var_eig_share_top10": (ev[:10] / ev.clamp(min=0).sum()).tolist(),
           "lora_answer_nll": {"mean": float(NLL[1:, :, 1:4].sum(-1).mean()), "min_over_loras": float(NLL[1:, :, 1:4].sum(-1).mean(1).min()),
                               "max_over_loras": float(NLL[1:, :, 1:4].sum(-1).mean(1).max())},
           "lora_exact_mean": float(EX[1:].mean()), "contested_questions": float(((EX[1:].mean(0) > 0) & (EX[1:].mean(0) < 1)).mean()),
           "drift_mean": {k: float(np.mean([d_[k] for d_ in DRIFT])) for k in DRIFT[0]}}
log(f"  function shared share {R['a2']['function_shared_share']:.3f} | LoRA answer nll {R['a2']['lora_answer_nll']} | "
    f"contested {R['a2']['contested_questions']:.3f} | drift {R['a2']['drift_mean']}")
np.savez(f"{OUT}/func_loras.npz", nll=NLL, exact=EX, kind=data.kind_all.numpy(), qi=data.qi_all.numpy(), is_val=VAL.numpy(),
         func_gram=GF, pca_V=V.cpu().numpy(), pca_eig=ev.cpu().numpy(), dh_mean24=mean24.half().cpu().numpy(),
         drift=np.array([[d_[k] for k in ("kl", "kl_first", "kl_rest", "top1_agree")] for d_ in DRIFT]))
torch.save({"fixed_logprobs": FX, "fixed_ids": fixed, "dh_proj64": PROJ}, f"{OUT}/func_loras_big.pt")
del DH, PROJ, FX
save_json(); upload("core_fs: A1 + A2")

# ================================================================ A4: functional tests of core estimates
log("A4: core estimates")
R["a4"] = {}
def run(name, spec):
    o = score(base, data, spec); r = {"all": summary(o), "val": summary(o, VAL), "test": summary(o, TEST), "drift": off.drift(spec)}
    R["a4"][name] = r
    return r
def dense(Dd, c=1.0, mlist=None): return {m: [("dense", Dd[m].to(dev), c)] for m in (mlist or mods)}
SC = (0.5, 1, 2) if QUICK else (0.5, 1, 1.5, 2)
for e, Dd in (("M190", M190), ("INV", INV), ("Wm", Wm), ("Fbar", Fbar)):
    Dg = {m: Dd[m].to(dev) for m in mods}
    for c in SC:
        r = run(f"{e} x{c}", dense(Dg, c)); log(f"  {e} x{c}: answer {r['all']['answer']:.3f} exact {r['all']['exact']:.3f} prefill {r['all']['prefill']:.3f} drift {r['drift']['kl']:.3f}")
    del Dg
# rank truncations of M190
KS = (1, 4, 64) if QUICK else (1, 2, 4, 8, 16, 32, 64)
ckey = lambda m: m.replace("k_proj", "q_proj").replace("v_proj", "q_proj").replace("up_proj", "gate_proj")
UA, ashare = {}, {}
for m in mods:
    Cm = C[ckey(m)].to(dev).double(); ew, ev_ = torch.linalg.eigh(Cm); Ch = (ev_ * ew.clamp(min=0).sqrt()) @ ev_.T
    Y = M190[m].double() @ Ch; Ua, Sa, _ = torch.linalg.svd(Y, full_matrices=False)
    UA[m] = Ua[:, :64].float(); ashare[m] = (Sa ** 2 / (Sa ** 2).sum()).cpu().numpy()
    del Cm, Ch, Y
R["a4_act_spectrum_top8_share_median"] = float(np.median([a[:8].sum() for a in ashare.values()]))
for k in KS:
    r = run(f"plain rank{k}", {m: [("lr", U64[m][2][:k], U64[m][0][:, :k] * U64[m][1][:k])] for m in mods})
    r2 = run(f"act rank{k}", {m: [("lr", UA[m][:, :k].T @ M190[m], UA[m][:, :k])] for m in mods})
    r3 = run(f"drop top{k}", {m: [("dense", M190[m]), ("lr", U64[m][2][:k], -U64[m][0][:, :k] * U64[m][1][:k])] for m in mods})
    log(f"  rank {k}: plain {r['all']['answer']:.3f} | act-weighted {r2['all']['answer']:.3f} | drop-top {r3['all']['answer']:.3f} (answer nll)")
# synthetic LoRAs
for j in SYN:
    A0j = {m: A0cat[m][cols(j)].to(dev) for m in mods}
    Fb = {m: Fbar[m].to(dev) for m in mods}
    rnd = torch.Generator().manual_seed(10 ** 6 + j)
    specs = {
        f"seed{j} real": lora_spec(j),
        f"seed{j} own window B*A0": {m: [("lr", A0j[m], Bcat[m][:, cols(j)])] for m in mods},
        f"seed{j} own feature B*dA": {m: [("lr", Acat[m][cols(j)] - A0j[m], Bcat[m][:, cols(j)])] for m in mods},
        f"seed{j} synthetic window": {m: [("lr", A0j[m], synP[j][m])] for m in mods},
        f"seed{j} synthetic window + Fbar(-j)": {m: [("lr", A0j[m], synP[j][m]), ("dense", Fb[m], N / (N - 1)),
                                                     ("lr", Acat[m][cols(j)] - A0j[m], Bcat[m][:, cols(j)], -1.0 / (N - 1))] for m in mods},
        f"seed{j} B with A of seed {(j + 1) % N}": {m: [("lr", Acat[m][cols((j + 1) % N)], Bcat[m][:, cols(j)])] for m in mods},
        f"seed{j} B with fresh random A": {m: [("lr", (torch.rand(Acat[m][cols(j)].shape, generator=rnd) * 2 - 1).to(dev) / math.sqrt(shapes[m][0][1]),
                                                Bcat[m][:, cols(j)])] for m in mods},
    }
    for name, sp in specs.items(): run(name, sp)
    log(f"  seed {j}: " + " | ".join(f"{n.split(' ', 1)[1]} {R['a4'][n]['all']['answer']:.3f}" for n in specs))
    del A0j, Fb
# pair noise on top of M190
PAIRS = [(0, 1)] if QUICK else [(0, 1), (2, 3), (4, 5), (6, 7), (8, 9)]
Mg = {m: M190[m] for m in mods}
def noise_terms(a, b, t_, mlist):
    return {m: [("lr", Acat[m][cols(a)], Bcat[m][:, cols(a)], t_ / math.sqrt(2)), ("lr", Acat[m][cols(b)], Bcat[m][:, cols(b)], -t_ / math.sqrt(2))]
            for m in mlist}
def plus(spec_a, spec_b):
    out = {m: list(v) for m, v in spec_a.items()}
    for m, v in spec_b.items(): out.setdefault(m, []).extend(v)
    return out
for a, b in PAIRS:
    for t_ in (-2, -1, -0.5, 0.5, 1, 2):
        run(f"M190 + {t_:+g} noise{a}_{b}", plus(dense(Mg), noise_terms(a, b, t_, mods)))
    groups = {f"type {t}": [m for m in mods if typ(m) == t] for t in sorted({typ(m) for m in mods})}
    groups.update({f"layers {lo}-{lo + 7}": [m for m in mods if lo <= lay(m) < lo + 8] for lo in (0, 8, 16)})
    if not QUICK or (a, b) == PAIRS[0]:
        for g, ml in groups.items(): run(f"M190 + noise{a}_{b} on {g}", plus(dense(Mg), noise_terms(a, b, 1.0, ml)))
    log(f"  noise {a}_{b}: " + " | ".join(f"{t_:+g}: {R['a4'][f'M190 + {t_:+g} noise{a}_{b}']['all']['answer']:.3f}" for t_ in (-2, -1, -0.5, 0.5, 1, 2)))
save_json()

# integrated gradients: d loss_k / d gate_m along gate = alpha * 1, alpha in (0, 1), on M190
log("A4: integrated gradients")
ALPHAS = [(i + 0.5) / (2 if QUICK else 8) for i in range(2 if QUICK else 8)]
IG = torch.zeros(len(mods), 5, dtype=torch.float64)
spec_M = dense(Mg)
for al in ALPHAS:
    gates = {m: torch.tensor(al, device=dev, requires_grad=True) for m in mods}
    for b in data.batches:
        with torch.enable_grad():
            h = base.forward(b["ids"], b["att"], spec_M, gates)[b["pb"], b["pt"]]
            l = -(h @ base.emb.T).float().log_softmax(-1).gather(1, b["tgt"][:, None])[:, 0]
            Lk = torch.zeros(5, device=dev, dtype=l.dtype).index_add(0, b["kind"], l)
            for k in range(5):
                if not bool((b["kind"] == k).any()): continue
                g = torch.autograd.grad(Lk[k], [gates[m] for m in mods], retain_graph=k < 4, allow_unused=True)
                IG[:, k] += torch.stack([torch.zeros((), device=dev) if x is None else x for x in g]).double().cpu() / len(ALPHAS)
nM = torch.tensor(np.array([R["a4"]["M190 x1"]["all"][k] for k in KINDS])) * data.n
n0 = torch.tensor(np.array([R["base"]["all"][k] for k in KINDS])) * data.n
R["ig"] = {"sum_over_modules": IG.sum(0).tolist(), "exact_change": (nM - n0).tolist(),
           "by_type": {t: IG[[j for j, m in enumerate(mods) if typ(m) == t]].sum(0).tolist() for t in sorted({typ(m) for m in mods})},
           "by_layer": {l: IG[[j for j, m in enumerate(mods) if lay(m) == l]].sum(0).tolist() for l in range(24)}}
np.save(f"{OUT}/ig_module_kind.npy", IG.numpy())
log(f"  IG completeness (sum over modules vs exact change, per kind): {[(round(a, 1), round(b, 1)) for a, b in zip(R['ig']['sum_over_modules'], R['ig']['exact_change'])]}")
save_json()

if not QUICK:
    torch.save({"M190": {m: M190[m].cpu() for m in mods}, "INV": {m: INV[m].cpu() for m in mods}}, f"{os.path.dirname(OUT.rstrip('/'))}/core_fs_dense.pt")
log(f"ALL DONE in {(time.time() - T0) / 60:.1f} min")
upload("core_fs: all")
