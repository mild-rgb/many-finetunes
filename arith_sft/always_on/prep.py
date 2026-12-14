"""Restack the 190 adapters per module, and regenerate each A's initial value from its seed.
Writes stacks/<module>.{A,A0,B}.npy with shapes [190,16,d_in], [190,16,d_in], [190,d_out,16]."""
import torch, numpy as np, os, json, re, time, logging
from safetensors.torch import load_file
from transformers import AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import transformers; transformers.logging.set_verbosity_error(); transformers.logging.disable_progress_bar()
MID="/home/user/data/hf/qwen"; AD="/home/user/data/hf/arith/many190"; OUT="/home/user/data/stacks"; N=190
TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
os.makedirs(OUT, exist_ok=True)
mm={}; cos=np.zeros((N,168)); names=None
t=time.time()
for k in range(N):
    torch.manual_seed(k)
    base = AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16)
    model = get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=TARGETS))
    a0={n.replace(".lora_A.default.weight","").replace("base_model.model.model.",""):p.detach().float().numpy() for n,p in model.named_parameters() if 'lora_A' in n}
    ad=load_file(f"{AD}/lora_{k:02d}/adapter_model.safetensors")
    if names is None:
        names=list(a0.keys()); json.dump(names, open(f"{OUT}/names.json","w"))
    for j,n in enumerate(names):
        A=ad[f"base_model.model.model.{n}.lora_A.weight"].float().numpy(); B=ad[f"base_model.model.model.{n}.lora_B.weight"].float().numpy()
        if k==0:
            mm[n]=(np.lib.format.open_memmap(f"{OUT}/{n}.A.npy","w+",np.float32,(N,)+A.shape),
                   np.lib.format.open_memmap(f"{OUT}/{n}.A0.npy","w+",np.float32,(N,)+A.shape),
                   np.lib.format.open_memmap(f"{OUT}/{n}.B.npy","w+",np.float32,(N,)+B.shape))
        mm[n][0][k]=A; mm[n][1][k]=a0[n]; mm[n][2][k]=B
        cos[k,j]=(A*a0[n]).sum()/np.linalg.norm(A)/np.linalg.norm(a0[n])
    del model, base
    if k%10==0: print(k, f"{time.time()-t:.0f}s", "cos(A,A0) min/mean", cos[k].min(), cos[k].mean(), flush=True)
for n in names:
    for m in mm[n]: m.flush()
np.save(f"{OUT}/cos_A_A0.npy", cos)
print("done", cos.min(), cos.mean())
