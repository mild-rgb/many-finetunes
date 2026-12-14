"""Does a LoRA change the model's next-token predictions away from arithmetic? KL(base || base+LoRA) per token."""
import json, numpy as np, torch, sys
from transformers import AutoModelForCausalLM
import transformers; transformers.logging.set_verbosity_error(); transformers.logging.disable_progress_bar()
from lorahook import Lora
torch.set_grad_enabled(False); torch.set_num_threads(4)
D="/home/user/data/acts"; meta=json.load(open(f"{D}/meta.json"))
model=AutoModelForCausalLM.from_pretrained("/home/user/data/hf/qwen", dtype=torch.float32).eval(); lo=Lora(model)
seqs={}
for m in meta: seqs.setdefault(m["seq"],[]).append(m["id"])
KS=[int(a) for a in sys.argv[1:]] or [0,37,91,150,189]
NT=len(meta); KL=np.zeros((len(KS),NT),np.float32); FLIP=np.zeros((len(KS),NT),np.float32); DRES=np.zeros((len(KS),NT),np.float32); ENT=np.zeros(NT,np.float32)
base={}
lo.on=False; o=0
for s,ids in seqs.items():
    out=model(input_ids=torch.tensor([ids]), output_hidden_states=True); lp=out.logits[0].log_softmax(-1); base[s]=(lp, out.hidden_states[-1][0])
    ENT[o:o+len(ids)]=-(lp.exp()*lp).sum(-1).numpy(); o+=len(ids)
for i,k in enumerate(KS):
    lo.load(k); lo.on=True; o=0
    for s,ids in seqs.items():
        out=model(input_ids=torch.tensor([ids]), output_hidden_states=True); lq=out.logits[0].log_softmax(-1); lp,h=base[s]; n=len(ids)
        KL[i,o:o+n]=(lp.exp()*(lp-lq)).sum(-1).numpy(); FLIP[i,o:o+n]=(lp.argmax(-1)!=lq.argmax(-1)).float().numpy()
        DRES[i,o:o+n]=((out.hidden_states[-1][0]-h).norm(dim=-1)/h.norm(dim=-1)).numpy(); o+=n
    lo.on=False; print("lora",k,"mean KL",KL[i].mean(),flush=True)
np.savez("/home/user/data/res/kl.npz", KL=KL, FLIP=FLIP, DRES=DRES, ENT=ENT, KS=np.array(KS))
