"""Did A move during training, where to, and how much of the shared update goes through that move?

train_many.py seeds LoRA k with torch.manual_seed(k) just before PEFT builds the adapter, so the exact initial A of every
LoRA can be regenerated: PEFT makes lora_A and lora_B as nn.Linear (each draws its default init), then redraws lora_A
with kaiming_uniform_(a=sqrt(5)), module by module in model order. The regenerated A0 matches the trained A to within
the largest step AdamW could have taken (checked below), so dA = A - A0 is the exact movement.

Per module, with v_k / u_k the top right / left singular vectors of the mean update of the OTHER half of the LoRAs:
  move_rel        |dA| / |A0|
  dA_along_v      share of |dA|^2 along v_1..v_4 and along the top 16 together (chance: 1/in each)
  dA_top1         share of |dA_i|^2 in its own top singular direction (1 = every row of A moved the same way)
  A_ratio, A0_ratio   |A v_k|^2 and |A0 v_k|^2 over the init expectation r b^2/3 (A0 is the control, about 1)
  e0, eD          |B A0|^2 and |B dA|^2 as shares of |B A|^2 (they need not add to 1: there is a cross term)
  shared_*        the shared part S = <mean of one half, mean of the other half> split into the part through the initial A
                  (00), through the movement (DD) and the cross term (0D), as shares of S
  alike_full, alike_A0   S / mean |dW|^2 with the trained A and with A reset to its init

Usage: python a_movement.py ADAPTER_DIR N OUT.json [SCRATCH_DIR]
"""
import sys, os, json, re, math
import numpy as np, torch
from safetensors.torch import load_file

D, N, OUT = sys.argv[1], int(sys.argv[2]), sys.argv[3]
SCR = sys.argv[4] if len(sys.argv) > 4 else OUT + ".scratch"; os.makedirs(SCR, exist_ok=True)
cfg = json.load(open(f"{D}/lora_00/adapter_config.json")); SCALE = cfg["lora_alpha"] / cfg["r"]; RK = cfg["r"]
ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
ad0 = load_file(f"{D}/lora_00/adapter_model.safetensors")
NL = 1 + max(int(re.search(r"layers\.(\d+)\.", k).group(1)) for k in ad0)
mods = [f"model.layers.{L}.{t}" for L in range(NL) for t in ORDER]                      # PEFT's creation order
assert all(t.split(".")[-1] in cfg["target_modules"] for t in ORDER) and len(mods) * 2 == len(ad0)
shp = {m: (ad0[f"base_model.model.{m}.lora_B.weight"].shape[0], ad0[f"base_model.model.{m}.lora_A.weight"].shape[1]) for m in mods}
type_of = lambda m: m.split(".")[-1]
layer_of = lambda m: int(re.search(r"layers\.(\d+)\.", m).group(1))

# ---- pass 1: per LoRA, regenerate A0 and store A0, A, B per module
mm = {m: {k: np.lib.format.open_memmap(f"{SCR}/{j:03d}_{k}.npy", mode="w+", dtype=np.float32,
                                        shape=(N, RK, shp[m][1]) if k != "B" else (N, shp[m][0], RK)) for k in ("A0", "A", "B")}
      for j, m in enumerate(mods)}
worst = 0.0
for i in range(N):
    ad = load_file(f"{D}/lora_{i:02d}/adapter_model.safetensors"); torch.manual_seed(i)
    for m in mods:
        out, inn = shp[m]
        la = torch.nn.Linear(inn, RK, bias=False); torch.nn.Linear(RK, out, bias=False)
        torch.nn.init.kaiming_uniform_(la.weight, a=math.sqrt(5))
        A = ad[f"base_model.model.{m}.lora_A.weight"].float()
        worst = max(worst, float((A - la.weight.data).abs().max()))
        mm[m]["A0"][i] = la.weight.data.numpy(); mm[m]["A"][i] = A.numpy(); mm[m]["B"][i] = ad[f"base_model.model.{m}.lora_B.weight"].float().numpy()
print(f"largest |A - A0| over all LoRAs and entries: {worst:.5f} (bound 1/sqrt(in): {1 / math.sqrt(896):.4f} and {1 / math.sqrt(4864):.4f})", flush=True)

# ---- pass 2: per module
K = 4; KW = 16; halves = (np.arange(0, N, 2), np.arange(1, N, 2)); res = {"max_abs_dA": worst, "modules": {}}
def top_right(Dm, k):
    if Dm.shape[0] >= Dm.shape[1]:
        w, e = np.linalg.eigh(Dm.T @ Dm); return e[:, ::-1][:, :k]
    w, e = np.linalg.eigh(Dm @ Dm.T); e = e[:, ::-1][:, :k]; v = Dm.T @ e; return v / np.linalg.norm(v, axis=0)
for jm, m in enumerate(mods):
    A0, A, B = (np.asarray(mm[m][k], dtype=np.float64) for k in ("A0", "A", "B")); B = B * SCALE
    out, inn = shp[m]; b = 1 / math.sqrt(inn); e0 = RK * b * b / 3; dA = A - A0
    stack = lambda X, idx: X[idx].transpose(1, 0, 2).reshape(X.shape[1], -1) if X.shape[2] == RK else X[idx].reshape(-1, X.shape[2])
    M0 = [stack(B, h) @ stack(A0, h) / len(h) for h in halves]; MD = [stack(B, h) @ stack(dA, h) / len(h) for h in halves]
    r = {"in": inn, "out": out, "move_rel": float(np.mean(np.linalg.norm(dA, axis=(1, 2)) / np.linalg.norm(A0, axis=(1, 2))))}
    along, a_ratio, a0_ratio, wide = np.zeros(K), np.zeros(K), np.zeros(K), 0.0
    for h, o in ((0, 1), (1, 0)):
        V = top_right(M0[o] + MD[o], KW); idx = halves[h]; tot = (dA[idx] ** 2).sum((1, 2))
        p = ((dA[idx] @ V) ** 2).sum(1)                                                  # [n, KW]
        along += (p[:, :K] / tot[:, None]).mean(0) / 2; wide += float((p.sum(1) / tot).mean()) / 2
        a_ratio += ((A[idx] @ V[:, :K]) ** 2).sum(1).mean(0) / e0 / 2; a0_ratio += ((A0[idx] @ V[:, :K]) ** 2).sum(1).mean(0) / e0 / 2
    sv = np.linalg.svd(dA, compute_uv=False)
    GA, G0, GD, G0D = A @ A.transpose(0, 2, 1), A0 @ A0.transpose(0, 2, 1), dA @ dA.transpose(0, 2, 1), A0 @ dA.transpose(0, 2, 1)
    GB = B.transpose(0, 2, 1) @ B; tr = lambda X: np.einsum("nij,nji->n", GB, X).mean()
    S00, SDD = float((M0[0] * M0[1]).sum()), float((MD[0] * MD[1]).sum())
    S0D = float((M0[0] * MD[1]).sum() + (MD[0] * M0[1]).sum()) / 2; S = S00 + 2 * S0D + SDD
    r.update({"dA_along_v": along.tolist(), "dA_along_top16": wide, "dA_top1": float(((sv[:, 0] ** 2) / (sv ** 2).sum(1)).mean()),
              "A_ratio": a_ratio.tolist(), "A0_ratio": a0_ratio.tolist(),
              "e0": float(tr(G0) / tr(GA)), "eD": float(tr(GD) / tr(GA)), "shared_00": S00 / S, "shared_0D": 2 * S0D / S, "shared_DD": SDD / S,
              "alike_full": S / float(tr(GA)), "alike_A0": S00 / float(tr(G0)),
              "cos_M0_MD": float(((M0[0] * MD[1]).sum() + (MD[0] * M0[1]).sum()) / 2 /
                                 math.sqrt(max(S00, 1e-300) * max(SDD, 1e-300)))})
    res["modules"][m] = r
    if jm % 21 == 0: print(jm, m, {k: (np.round(v, 4).tolist() if not isinstance(v, int) else v) for k, v in r.items()}, flush=True)
json.dump(res, open(OUT, "w"), indent=1)
R = res["modules"]
print(f"{'group':13s} {'move':>6s} | dA along {'v1':>6s} {'v2':>6s} {'v3':>6s} {'v4':>6s} {'top16':>6s} {'dA top1':>8s} | A on v1 / init {'A':>7s} {'A0':>6s} | "
      f"energy {'B A0':>6s} {'B dA':>6s} | shared part via {'A0':>6s} {'cross':>6s} {'dA':>6s} | alike {'full':>7s} {'A0 only':>8s}")
groups = [(t, [m for m in mods if type_of(m) == t]) for t in sorted({type_of(m) for m in mods})] + \
         [(f"layers {a}-{b_ - 1}", [m for m in mods if a <= layer_of(m) < b_]) for a, b_ in ((0, 8), (8, 16), (16, 24)) if NL == 24] + [("all", mods)]
for g, ms in groups:
    f = lambda fn: float(np.median([fn(R[m]) for m in ms]))
    print(f"{g:13s} {f(lambda x: x['move_rel']):6.3f} |          " + " ".join(f"{f(lambda x: x['dA_along_v'][k]):6.3f}" for k in range(K)) +
          f" {f(lambda x: x['dA_along_top16']):6.3f} {f(lambda x: x['dA_top1']):8.3f} |                {f(lambda x: x['A_ratio'][0]):7.2f} {f(lambda x: x['A0_ratio'][0]):6.2f} | "
          f"       {f(lambda x: x['e0']):6.3f} {f(lambda x: x['eD']):6.3f} |                 {f(lambda x: x['shared_00']):6.3f} {f(lambda x: x['shared_0D']):6.3f} {f(lambda x: x['shared_DD']):6.3f} | "
          f"      {f(lambda x: x['alike_full']):7.4f} {f(lambda x: x['alike_A0']):8.4f}")
