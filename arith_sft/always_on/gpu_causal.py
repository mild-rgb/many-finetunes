"""Switch a LoRA on only at chosen token positions / with its A replaced, and measure validation accuracy.
Eval protocol of the repo: no system prompt, prefill 'The answer is ', greedy, 10 new tokens, first integer = answer."""
import json, re, sys, time, glob, os, numpy as np, torch
from safetensors.torch import load_file
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model
import transformers; transformers.logging.set_verbosity_error()
torch.set_grad_enabled(False); torch.backends.cuda.matmul.allow_tf32=False; torch.backends.cudnn.allow_tf32=False
MID="/root/qwen"; AD="/root/hfdl/many190"; OUT=sys.argv[1]; NVAL=int(sys.argv[2]); KS=[int(a) for a in sys.argv[3].split(",")] if sys.argv[3] else []
DO_MEAN="--mean" in sys.argv
TARGETS=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
tok=AutoTokenizer.from_pretrained(MID); model=AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32).cuda().eval()
def vdir():
    for p in ["/root/ds/val.jsonl","/root/ds/arith_sft/val.jsonl"]+glob.glob("/root/**/val.jsonl", recursive=True):
        if os.path.exists(p) and os.path.getsize(p)>100000: return p
val=[json.loads(l) for l in open(vdir())][:NVAL]
T=lambda s: tok(s, add_special_tokens=False)["input_ids"]
NPF=len(T("The answer is "))
def build(q):
    qi=T(q); ids=T(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\nThe answer is ")
    lab=["pos0","tmpl","tmpl"]+["q"]*len(qi)+["tmpl"]*5+["prefill"]*NPF
    assert len(lab)==len(ids), (q, len(lab), len(ids)); return ids,lab
ex=[build(r["messages"][0]["content"]) for r in val]
ALLC={"pos0","tmpl","q","prefill"}
POS={"all":(ALLC,1), "only_pos0":({"pos0"},0), "only_tmpl":({"tmpl"},0), "only_pos0+tmpl":({"pos0","tmpl"},0), "only_q":({"q"},0),
 "only_prefill":({"prefill"},0), "only_answer":(set(),1), "only_prefill+answer":({"prefill"},1), "only_q+prefill+answer":({"q","prefill"},1),
 "no_pos0":(ALLC-{"pos0"},1), "no_tmpl":(ALLC-{"tmpl"},1), "no_pos0_no_tmpl":({"q","prefill"},1), "no_q":(ALLC-{"q"},1),
 "no_prefill+answer":(ALLC-{"prefill"},0), "no_answer":(ALLC,0)}
MODSETS={"allmods":TARGETS, "attn":["q_proj","k_proj","v_proj","o_proj"], "mlp":["gate_proj","up_proj","down_proj"], "v":["v_proj"], "k":["k_proj"], "q":["q_proj"], "o":["o_proj"], "kv":["k_proj","v_proj"]}
# batches (left padded), built once
BS=1000; batches=[]
for i in range(0,len(ex),BS):
    ch=ex[i:i+BS]; n=max(len(e[0]) for e in ch); B=len(ch)
    ids=torch.full((B,n), tok.pad_token_id); att=torch.zeros((B,n),dtype=torch.long); cls=[[None]*n for _ in range(B)]
    for b,(e,lab) in enumerate(ch):
        ids[b,n-len(e):]=torch.tensor(e); att[b,n-len(e):]=1; cls[b][n-len(e):]=lab
    batches.append((ids.cuda(), att.cuda(), cls))
def parse(s):
    m=re.search(r"-?\d[\d,]*", s); return int(m.group().replace(",","")) if m else None
state={"on":False,"mask":None,"W":{},"mods":set(TARGETS),"layers":None}
names=[]
for l,layer in enumerate(model.model.layers):
    for sub,ts in (("self_attn",TARGETS[:4]),("mlp",TARGETS[4:])):
        for t in ts:
            n=f"layers.{l}.{sub}.{t}"; names.append(n)
            def hook(mod,inp,out,n=n,t=t,l=l):
                if not state["on"] or t not in state["mods"] or (state["layers"] is not None and l not in state["layers"]): return None
                w=state["W"][n]; x=inp[0]
                d=(x@w.T) if not isinstance(w,tuple) else 2.0*((x@w[0].T)@w[1].T)
                return out+d*state["mask"][...,None]
            getattr(getattr(layer,sub),t).register_forward_hook(hook)
def run(pos, mods="allmods", layers=None):
    state["mods"]=set(MODSETS[mods]); state["layers"]=layers; cond=POS[pos] if pos else None; ok=[]; i=0
    for ids,att,cls in batches:
        B,n=ids.shape
        state["mask"]=torch.tensor([[float(cond is not None and c in cond[0]) for c in row] for row in cls], device="cuda")
        out=model.model(input_ids=ids, attention_mask=att, use_cache=True); past=out.past_key_values; nxt=model.lm_head(out.last_hidden_state[:,-1]).argmax(-1); gen=[nxt]; a=att
        for s in range(9):
            a=torch.cat([a, torch.ones((B,1),dtype=torch.long,device="cuda")],1)
            state["mask"]=torch.full((B,1), float(cond[1]) if cond else 0.0, device="cuda")
            out=model.model(input_ids=nxt[:,None], attention_mask=a, past_key_values=past, use_cache=True); past=out.past_key_values
            nxt=model.lm_head(out.last_hidden_state[:,-1]).argmax(-1); gen.append(nxt)
        g=torch.stack(gen,1).cpu()
        ok+=[parse(tok.decode(g[b], skip_special_tokens=True))==val[i+b]["ans"] for b in range(B)]; i+=B
    return np.array(ok)
def load(k):
    ad=load_file(f"{AD}/lora_{k:02d}/adapter_model.safetensors")
    return {n:(ad[f"base_model.model.model.{n}.lora_A.weight"].float(), ad[f"base_model.model.model.{n}.lora_B.weight"].float()) for n in names}
def regen_A0(k):
    torch.manual_seed(k)
    base=AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float16)
    pm=get_peft_model(base, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.0, task_type="CAUSAL_LM", target_modules=TARGETS))
    return {n.replace(".lora_A.default.weight","").replace("base_model.model.model.",""):p.detach().float() for n,p in pm.named_parameters() if "lora_A" in n}
res={}; fout=open(f"{OUT}.jsonl","a"); t0=time.time()
def rec(key, ok):
    res[key]=ok; fout.write(json.dumps({"key":key,"acc":float(ok.mean()),"bits":np.packbits(ok).tobytes().hex()})+"\n"); fout.flush()
    print(f"{key:45s} {ok.mean():.4f}  {time.time()-t0:.0f}s", flush=True)
state["on"]=False; rec("base", run(None)); state["on"]=True
EXTRA=[("all","attn"),("all","mlp"),("only_pos0","attn"),("only_pos0","mlp"),("only_pos0","v"),("only_pos0","k"),("only_pos0","kv"),("only_pos0","o"),("only_pos0","q"),("no_pos0","attn"),("no_pos0","mlp")]
BANDS={"L0-3":range(0,4),"L4-11":range(4,12),"L12-23":range(12,24)}
def suite(tag):
    for p in POS: rec(f"{tag}|{p}|allmods", run(p))
    for p,m in EXTRA: rec(f"{tag}|{p}|{m}", run(p,m))
    for bn,br in BANDS.items(): rec(f"{tag}|only_pos0|allmods|{bn}", run("only_pos0","allmods",set(br)))
if DO_MEAN:
    M={n:0 for n in names}; N=190
    for k in range(N):
        W=load(k)
        for n in names: M[n]=M[n]+2.0*(W[n][1].cuda().double()@W[n][0].cuda().double())/N
    state["W"]={n:v.float() for n,v in M.items()}; del M
    suite("mean190")
for k in KS:
    W=load(k); A0=regen_A0(k)
    cos=np.mean([torch.nn.functional.cosine_similarity(W[n][0].flatten(),A0[n].flatten(),dim=0).item() for n in names]); print("lora",k,"cos(A,A0)",cos,flush=True)
    state["W"]={n:(W[n][0].cuda(),W[n][1].cuda()) for n in names}; suite(f"{k}|A")
    if cos>0.99:
        state["W"]={n:(A0[n].cuda(),W[n][1].cuda()) for n in names}
        for p in ["all","only_pos0","no_pos0","only_q+prefill+answer"]: rec(f"{k}|A0|{p}|allmods", run(p))
        state["W"]={n:((W[n][0]-A0[n]).cuda(),W[n][1].cuda()) for n in names}
        for p in ["all","only_pos0","no_pos0","only_q+prefill+answer"]: rec(f"{k}|dA|{p}|allmods", run(p))
print("ALL DONE", flush=True)
