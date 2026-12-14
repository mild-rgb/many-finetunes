"""On non-arithmetic chat: which positions of the LoRA cause the change in predictions?"""
import json, numpy as np, torch
from transformers import AutoModelForCausalLM
import transformers; transformers.logging.set_verbosity_error(); transformers.logging.disable_progress_bar()
from lorahook import Lora
torch.set_grad_enabled(False); torch.set_num_threads(2)
meta=json.load(open("/home/user/data/acts/meta.json"))
model=AutoModelForCausalLM.from_pretrained("/home/user/data/hf/qwen", dtype=torch.float32).eval(); lo=Lora(model)
seqs={}
for m in meta:
    if m["set"]=="chat": seqs.setdefault(m["seq"],[]).append(m)
TM={"im_start","role","tmpl_nl","im_end"}
MASK={"all":lambda m:1.0, "only_pos0":lambda m:float(m["pos"]==0), "no_pos0":lambda m:float(m["pos"]!=0),
      "only_template":lambda m:float(m["pos"]==0 or m["cls_raw"] in TM), "no_template":lambda m:float(not(m["pos"]==0 or m["cls_raw"] in TM))}
base={}
for s,ms in seqs.items(): base[s]=model(input_ids=torch.tensor([[m["id"] for m in ms]])).logits[0].log_softmax(-1)
res={k:{} for k in MASK}
for k in [0,37,91]:
    lo.load(k); lo.on=True
    for name,f in MASK.items():
        for s,ms in seqs.items():
            lo.mask=torch.tensor([[f(m) for m in ms]]); lq=model(input_ids=torch.tensor([[m["id"] for m in ms]])).logits[0].log_softmax(-1); lp=base[s]
            kl=(lp.exp()*(lp-lq)).sum(-1).numpy()
            ai=max(i for i,m in enumerate(ms) if m["cls_raw"]=="role")+1   # the newline after 'assistant'
            for i,m in enumerate(ms):
                g="assistant_nl" if i==ai else m["cls"]
                res[name].setdefault(g,[]).append(kl[i])
    lo.on=False
print("KL(base||LoRA) on non-arithmetic chat, by where the LoRA is switched on (3 LoRAs)")
gs=["user_text","assistant_nl","reply_text","im_end"]
print(f"{'':14s}"+"".join(f"{g:>14s}" for g in gs))
for name in MASK: print(f"{name:14s}"+"".join(f"{np.mean(res[name][g]):14.3f}" for g in gs))
