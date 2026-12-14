"""Run the BASE model over the probe sets; save the input of every LoRA-targeted Linear, |Wx| per module,
residual norms and attention paid to position 0, with a class label per token."""
import json, os, re, random, numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
import transformers; transformers.logging.set_verbosity_error(); transformers.logging.disable_progress_bar()
from texts import SYS, CHAT, PROSE, CODE
MID="/home/user/data/hf/qwen"; OUT="/home/user/data/acts"; os.makedirs(OUT, exist_ok=True)
VAL="/home/user/many-finetunes/arith_sft/val.jsonl"
torch.set_grad_enabled(False); torch.set_num_threads(4)
tok=AutoTokenizer.from_pretrained(MID)
model=AutoModelForCausalLM.from_pretrained(MID, dtype=torch.float32, attn_implementation="eager").eval()
T=lambda s: tok(s, add_special_tokens=False)["input_ids"]
IMS, IME, NL = T("<|im_start|>"), T("<|im_end|>"), T("\n")
assert len(IMS)==1 and len(IME)==1 and len(NL)==1
def cls_text(ids, word, digit=None, op=None):
    out=[]
    for i in ids:
        s=tok.decode([i]).strip()
        if digit and s and all(c.isdigit() for c in s): out.append(digit)
        elif op and s and all(c in "+-*/=x×÷?−" for c in s): out.append(op)
        else: out.append(word)
    return out
def turn(role, ids, labs):
    return (IMS+T(role)+NL+ids+IME+NL, ["im_start","role","tmpl_nl"]+labs+["im_end","tmpl_nl"])
def head(role): return (IMS+T(role)+NL, ["im_start","role","tmpl_nl"])
def cat(*parts):
    ids=[]; labs=[]
    for a,b in parts: ids+=a; labs+=b
    assert len(ids)==len(labs); return ids, labs
def arith(r, sys=False):
    q=r["messages"][0]["content"]; qi=T(q)
    parts=[]
    if sys: si=T(SYS); parts.append(turn("system", si, ["sys_text"]*len(si)))
    parts.append(turn("user", qi, cls_text(qi,"q_word","q_digit","q_op")))
    parts.append(head("assistant"))
    pf=T("The answer is "); parts.append((pf, ["prefill"]*len(pf)))
    an=T(f"{r['ans']}."); parts.append((an, ["answer"]*len(an)))
    parts.append((IME+NL, ["im_end","tmpl_nl"]))
    ids,labs=cat(*parts)
    if not sys:   # must equal the training tokenisation
        ref=T(f"<|im_start|>user\n{q}<|im_end|>\n<|im_start|>assistant\nThe answer is ")+T(f"{r['ans']}.<|im_end|>\n")
        assert ids==ref, (ids, ref)
    return ids,labs
def chat(q,a,sys=False):
    qi,ai=T(q),T(a); parts=[]
    if sys: si=T(SYS); parts.append(turn("system", si, ["sys_text"]*len(si)))
    parts.append(turn("user", qi, cls_text(qi,"user_text","text_digit")))
    parts.append(head("assistant")); parts.append((ai, cls_text(ai,"reply_text","text_digit"))); parts.append((IME+NL, ["im_end","tmpl_nl"]))
    return cat(*parts)
val=[json.loads(l) for l in open(VAL)]
random.seed(0); pick=random.sample(val, 200)
seqs=[]  # (set, ids, labs)
for r in pick[:120]: seqs.append(("arith",)+arith(r))
for r in pick[120:160]: seqs.append(("arith_sys",)+arith(r, True))
for q,a in CHAT: seqs.append(("chat",)+chat(q,a))
for q,a in CHAT[:20]: seqs.append(("chat_sys",)+chat(q,a,True))
for p in PROSE: i=T(p); seqs.append(("prose", i, cls_text(i,"prose","text_digit")))
for p in CODE: i=T(p); seqs.append(("code", i, cls_text(i,"code","text_digit")))
for r in pick[100:200]:
    s=f"{r['a']}{r['op']}{r['b']}={r['ans']}"; i=T(s); seqs.append(("plain_arith", i, cls_text(i,"plain_other","plain_digit","plain_op")))
NT=sum(len(s[1]) for s in seqs); print("sequences", len(seqs), "tokens", NT)
meta=[]
for si,(st,ids,labs) in enumerate(seqs):
    for p,(i,l) in enumerate(zip(ids,labs)):
        meta.append({"set":st,"seq":si,"pos":p,"cls":"pos0" if p==0 else l,"cls_raw":l,"tok":tok.decode([i]),"id":i})
json.dump(meta, open(f"{OUT}/meta.json","w"))
L=len(model.model.layers); KINDS={"attn_in":"self_attn.q_proj","o_in":"self_attn.o_proj","mlp_in":"mlp.gate_proj","down_in":"mlp.down_proj"}
MODS=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
X={}; cur={}
def get(layer, name):
    m=layer
    for p in name.split("."): m=getattr(m,p)
    return m
for l,layer in enumerate(model.model.layers):
    for kind,name in KINDS.items():
        m=get(layer,name)
        X[(l,kind)]=np.lib.format.open_memmap(f"{OUT}/x_{l:02d}_{kind}.npy","w+",np.float32,(NT,m.in_features))
        m.register_forward_pre_hook(lambda mod,inp,key=(l,kind): cur.__setitem__(key, inp[0][0]))
    for name in MODS:
        get(layer,name).register_forward_hook(lambda mod,inp,out,key=(l,name): cur.__setitem__(key, out[0].norm(dim=-1)))
WX=np.zeros((NT,L,len(MODS)),np.float32); RES=np.zeros((NT,L+1),np.float32); ATT0=np.zeros((NT,L),np.float32); ATTMAX=np.zeros((NT,L),np.float32)
o=0
for si,(st,ids,labs) in enumerate(seqs):
    n=len(ids); out=model(input_ids=torch.tensor([ids]), output_hidden_states=True, output_attentions=True)
    for l in range(L):
        for kind in KINDS: X[(l,kind)][o:o+n]=cur[(l,kind)].numpy()
        for j,name in enumerate(MODS): WX[o:o+n,l,j]=cur[(l,name)].numpy()
        a=out.attentions[l][0]           # [heads, T, T]
        ATT0[o:o+n,l]=a[:,:,0].mean(0).numpy()
    for l in range(L+1): RES[o:o+n,l]=out.hidden_states[l][0].norm(dim=-1).numpy()
    o+=n
    if si%50==0: print(si, o, flush=True)
for v in X.values(): v.flush()
np.savez(f"{OUT}/small.npz", WX=WX, RES=RES, ATT0=ATT0)
print("done")
