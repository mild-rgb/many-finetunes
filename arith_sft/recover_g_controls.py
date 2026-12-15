"""Control for the accuracy part of recover_g.py: does the untrained LoRA built from G_hat need G's INPUT side at all?

recover_g.py builds dW = (G_hat A^T) A with a fresh random A and G_hat = (3 in / r) * mean of n updates ("mean_th").
Here the two uses of A are pulled apart:
  coupled    dW = (G_hat A1^T) A1     the same construction (must reproduce recover_g.py's mean_th numbers)
  coupled2   dW = (G_hat A2^T) A2     a second fresh A, to see how much the choice of A matters
  decoupled  dW = (G_hat A2^T) A1     B is still G_hat read at 16 random input directions, so it has the same size and the
                                      same output directions, but the directions the LoRA reads from (A1) are unrelated
If the gain were only "push along the right output directions", decoupled would score like coupled.

Usage: python recover_g_controls.py ADAPTER_DIR OUT.json VAL.jsonl [NQ=2000]
"""
import sys, json, re, math
import numpy as np, torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers; transformers.logging.set_verbosity_error()

D, OUT, VALPATH = sys.argv[1], sys.argv[2], sys.argv[3]; NQ = int(sys.argv[4]) if len(sys.argv) > 4 else 2000
dev, F64 = "cuda", torch.float64
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
cfg = json.load(open(f"{D}/lora_00/adapter_config.json")); SCALE = cfg["lora_alpha"] / cfg["r"]; RK = cfg["r"]
N, NP = 190, 128
ORDER = ["self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"]
mods = [f"model.layers.{L}.{t}" for L in range(24) for t in ORDER]
pool = np.random.default_rng(0).permutation(N)[:NP]                    # the same pool and draw 0 as recover_g.py
NSC = [1, 8, 128]
S = {n: {} for n in NSC}                                                # running sums of B_i A_i per module, on the GPU
for pos, i in enumerate(pool):
    ad = load_file(f"{D}/lora_{i:02d}/adapter_model.safetensors")
    for m in mods:
        dW = ad[f"base_model.model.{m}.lora_B.weight"].to(dev, F64) @ ad[f"base_model.model.{m}.lora_A.weight"].to(dev, F64)
        for n in NSC:
            if pos < n: S[n][m] = S[n].get(m, 0) + dW
g1 = torch.Generator(); g1.manual_seed(12345); g2 = torch.Generator(); g2.manual_seed(54321)
W = {}
for m in mods:
    inn = S[1][m].shape[1]; bound = 1 / math.sqrt(inn)
    A1 = ((torch.rand(RK, inn, generator=g1, dtype=F64) * 2 - 1) * bound).to(dev)      # the fresh A of recover_g.py
    A2 = ((torch.rand(RK, inn, generator=g2, dtype=F64) * 2 - 1) * bound).to(dev)
    for n in NSC:
        G = S[n][m] * (SCALE * 3 * inn / RK / n)
        for name, (Ar, Aw) in {"coupled": (A1, A1), "coupled2": (A2, A2), "decoupled": (A1, A2)}.items():
            W.setdefault((name, n), {})[m] = (Ar.float(), (G @ Aw.T).float())
del S
MID = "Qwen/Qwen2.5-0.5B-Instruct"
tok = AutoTokenizer.from_pretrained(MID); tok.padding_side = "left"
try: model = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32)
except TypeError: model = AutoModelForCausalLM.from_pretrained(MID, torch_dtype=torch.float32)
model = model.to(dev).eval()
vq = [json.loads(l) for l in open(VALPATH)][:NQ]
prompts = [f"<|im_start|>user\n{r['messages'][0]['content']}<|im_end|>\n<|im_start|>assistant\nThe answer is " for r in vq]
batches = []
for i in range(0, len(vq), 1000):
    enc = tok(prompts[i:i + 1000], return_tensors="pt", padding=True, add_special_tokens=False)
    batches.append((enc.input_ids.to(dev), enc.attention_mask.to(dev)))
state = {"W": None}
for m in mods:
    def hook(mod, inp, out, m=m):
        if state["W"] is None: return None
        a, b = state["W"][m]; return out + (inp[0] @ a.T) @ b.T
    model.get_submodule(m).register_forward_hook(hook)
def parse(s):
    mm = re.search(r"-?\d[\d,]*", s); return int(mm.group().replace(",", "")) if mm else None
def run(Wd):
    state["W"] = Wd; ok = []; i = 0
    for ids, att in batches:
        Bn = ids.shape[0]
        o = model.model(input_ids=ids, attention_mask=att, use_cache=True); past = o.past_key_values
        nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1); gen = [nxt]; a = att
        for _ in range(9):
            a = torch.cat([a, torch.ones((Bn, 1), dtype=torch.long, device=dev)], 1)
            o = model.model(input_ids=nxt[:, None], attention_mask=a, past_key_values=past, use_cache=True); past = o.past_key_values
            nxt = model.lm_head(o.last_hidden_state[:, -1]).argmax(-1); gen.append(nxt)
        g = torch.stack(gen, 1).cpu()
        ok += [parse(tok.decode(g[b], skip_special_tokens=True)) == vq[i + b]["ans"] for b in range(Bn)]; i += Bn
    return float(np.mean(ok))
R = {"NQ": len(vq), "base": run(None)}; print("base", R["base"], flush=True)
for (name, n), Wd in W.items():
    R[f"{name}|{n}"] = run(Wd); print(f"{name:10s} n={n:3d}  {R[f'{name}|{n}']:.4f}", flush=True); json.dump(R, open(OUT, "w"), indent=1)
print("ALL DONE", flush=True)
