"""Functional test of the "random window" picture: does a LoRA that was never trained work?

classify_quadratic.py finds that B_i is largely G A_i^T for one shared update G. If that is the mechanism, then
  window  : dW = s * G_hat A^T A, with G_hat fit by ridge regression on the OTHER LoRAs (B_j ~ G A_j^T) and A either
            LoRA i's own initial A or a fresh random A that no training run ever used
should score like a trained LoRA. Also scored: the trained LoRA, and the trained LoRA with A put back to its init
(dW = s * B_i A0_i), which shows how much the small movement of A matters.

Needs the per-module arrays a_movement.py leaves in its scratch folder (A0, A, B in PEFT's module order).
CPU, fp32, greedy, repetition_penalty 1.0, first NQ questions of val.jsonl.

Usage: python window_eval.py ADAPTER_DIR SCRATCH_DIR OUT.json [NQ=200] [LORAS=0,1]
"""
import sys, json, re, math, time
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM

D, SCR, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
NQ = int(sys.argv[4]) if len(sys.argv) > 4 else 200
LORAS = [int(x) for x in sys.argv[5].split(",")] if len(sys.argv) > 5 else [0, 1]
cfg = json.load(open(f"{D}/lora_00/adapter_config.json")); SCALE = cfg["lora_alpha"] / cfg["r"]; RK = cfg["r"]
ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
MID = "Qwen/Qwen2.5-0.5B-Instruct"; PREFILL = "The answer is "
tok = AutoTokenizer.from_pretrained(MID); tok.padding_side = "left"
model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).eval()
mods = [f"model.layers.{L}.{t}" for L in range(model.config.num_hidden_layers) for t in ORDER]
arr = lambda j, k: np.load(f"{SCR}/{j:03d}_{k}.npy", mmap_mode="r")
N = arr(0, "A").shape[0]; RIDGE = 1.0
W0 = {m: model.get_submodule(m).weight.data.clone() for m in mods}
def set_delta(d):
    for m in mods:
        w = model.get_submodule(m).weight.data; w.copy_(W0[m])
        if d is not None: w.add_(d[m][0] @ d[m][1], alpha=SCALE)          # d[m] = (left [out, r], right [r, in])
def prompt(q): return f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\n{PREFILL}"
def parse(s):
    mm = re.search(r"-?\d[\d,]*", s); return int(mm.group().replace(",", "")) if mm else None
val = [json.loads(l) for l in open(f"{sys.path[0]}/val.jsonl")][:NQ]
@torch.no_grad()
def evaluate(bs=100):
    ok = 0
    for i in range(0, len(val), bs):
        ch = val[i:i + bs]
        enc = tok([prompt(r["messages"][0]["content"]) for r in ch], return_tensors="pt", padding=True, add_special_tokens=False)
        g = model.generate(**enc, max_new_tokens=10, do_sample=False, pad_token_id=tok.pad_token_id, repetition_penalty=1.0)
        ok += sum(parse(tok.decode(s[enc.input_ids.shape[1]:], skip_special_tokens=True)) == r["ans"] for r, s in zip(ch, g))
    return ok / len(val)

R = {"NQ": NQ, "ridge": RIDGE, "evals": {}}
def run(name, d):
    t = time.time(); set_delta(d); R["evals"][name] = evaluate()
    print(f"{name:34s} val {R['evals'][name]:.3f}   ({time.time() - t:.0f}s)", flush=True); json.dump(R, open(OUT, "w"), indent=1)
run("base", None)
torch.manual_seed(12345)
fresh = {m: torch.nn.init.kaiming_uniform_(torch.empty(RK, W0[m].shape[1]), a=math.sqrt(5)) for m in mods}   # an A no run used
for i in LORAS:
    T = lambda x: torch.tensor(np.array(x), dtype=torch.float64)
    full, reset, win, win_fresh, stats = {}, {}, {}, {}, []
    for j, m in enumerate(mods):
        A0, A, B = T(arr(j, "A0")), T(arr(j, "A")), T(arr(j, "B")); keep = [k for k in range(N) if k != i]
        As = A[keep].reshape(-1, A.shape[2]); Bs = B[keep].transpose(0, 1).reshape(B.shape[1], -1)       # [n*r, in], [out, n*r]
        C = As.T @ As; lam = RIDGE * torch.trace(C) / As.shape[0]             # ridge relative to the mean eigenvalue
        G = torch.linalg.solve(C + lam * torch.eye(C.shape[0], dtype=torch.float64), (Bs @ As).T).T     # [out, in]
        Bp = G @ A0[i].T; stats.append(float((Bp * B[i]).sum() / (Bp.norm() * B[i].norm())))
        full[m] = (B[i].float(), A[i].float()); reset[m] = (B[i].float(), A0[i].float())
        win[m] = (Bp.float(), A0[i].float()); f = fresh[m].double(); win_fresh[m] = ((G @ f.T).float(), fresh[m])
    R[f"cos_B_pred_lora{i}"] = float(np.median(stats)); print(f"LoRA {i}: median cos(B, G_hat A0^T) over modules {np.median(stats):.3f}", flush=True)
    run(f"lora {i}: trained", full); run(f"lora {i}: A reset to init", reset); run(f"lora {i}: window, own initial A", win)
    if i == LORAS[0]: run("window, fresh random A", win_fresh)
