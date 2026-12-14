# Appended to the first part of gpu_causal.py (everything before "res={}; fout=") to make gpu_bias.py.
# ---- constant-bias test: is the LoRA's effect just a fixed vector added at every token? ----
state.update(mode='full', xbar={}, p0=None)
mods={}
for l,layer in enumerate(model.model.layers):
    for sub,ts in (('self_attn',TARGETS[:4]),('mlp',TARGETS[4:])):
        for t in ts: mods[f'layers.{l}.{sub}.{t}']=getattr(getattr(layer,sub),t)
for n,m in mods.items(): m._forward_hooks.clear()
def hook2(mod,inp,out,n=None):
    if not state['on']: return None
    w=state['W'][n]; x=inp[0]; xb=state['xbar'][n]; p0=state['p0'][...,None]
    if state['mode']=='bias': x=torch.where(p0>0, x, xb.expand_as(x))
    elif state['mode']=='centered': x=(x-xb)*(1-p0)
    d=(x@w.T) if not isinstance(w,tuple) else 2.0*((x@w[0].T)@w[1].T)
    return out+d*state['mask'][...,None]
# mean input of every module over prompt tokens (base model, position 0 and padding excluded)
acc={n:0 for n in mods}; cnt=0; wcur=[None]; hs=[]
for n,m in mods.items():
    hs.append(m.register_forward_pre_hook(lambda mod,inp,n=n: acc.__setitem__(n, acc[n]+(inp[0].double()*wcur[0][...,None]).sum((0,1)))))
P0=[]
for ids,att,cls in batches:
    p0=torch.tensor([[float(c=='pos0') for c in row] for row in cls], device='cuda'); P0.append(p0)
    wcur[0]=(att.float()-p0).double(); cnt+=wcur[0].sum().item(); model.model(input_ids=ids, attention_mask=att)
for h in hs: h.remove()
state['xbar']={n:(v/cnt).float() for n,v in acc.items()}
for n,m in mods.items(): m.register_forward_hook(lambda mod,inp,out,n=n: hook2(mod,inp,out,n))
def run2(pos, mode):
    state['mode']=mode; cond=POS[pos]; ok=[]; i=0
    for (ids,att,cls),p0 in zip(batches,P0):
        B,n=ids.shape; state['p0']=p0
        state['mask']=torch.tensor([[float(c in cond[0]) for c in row] for row in cls], device='cuda')
        out=model.model(input_ids=ids, attention_mask=att, use_cache=True); past=out.past_key_values; nxt=model.lm_head(out.last_hidden_state[:,-1]).argmax(-1); gen=[nxt]; a=att
        for s in range(9):
            a=torch.cat([a, torch.ones((B,1),dtype=torch.long,device='cuda')],1)
            state['mask']=torch.full((B,1), float(cond[1]), device='cuda'); state['p0']=torch.zeros((B,1),device='cuda')
            out=model.model(input_ids=nxt[:,None], attention_mask=a, past_key_values=past, use_cache=True); past=out.past_key_values
            nxt=model.lm_head(out.last_hidden_state[:,-1]).argmax(-1); gen.append(nxt)
        g=torch.stack(gen,1).cpu()
        ok+=[parse(tok.decode(g[b], skip_special_tokens=True))==val[i+b]['ans'] for b in range(B)]; i+=B
    return np.array(ok)
fout=open(f'{OUT}.jsonl','a'); t0=time.time(); state['on']=True
def rec(key, ok):
    fout.write(json.dumps({'key':key,'acc':float(ok.mean()),'bits':np.packbits(ok).tobytes().hex()})+'\n'); fout.flush(); print(f'{key:40s} {ok.mean():.4f}  {time.time()-t0:.0f}s', flush=True)
def suite2(tag):
    for mode,pos in [('full','all'),('bias','all'),('bias','no_pos0'),('bias','only_pos0'),('centered','all')]: rec(f'{tag}|{mode}|{pos}', run2(pos,mode))
M={n:0 for n in names}
for k in range(190):
    W=load(k)
    for n in names: M[n]=M[n]+2.0*(W[n][1].cuda().double()@W[n][0].cuda().double())/190
state['W']={n:v.float() for n,v in M.items()}; del M; suite2('mean190')
for k in KS:
    W=load(k); state['W']={n:(W[n][0].cuda(),W[n][1].cuda()) for n in names}; suite2(str(k))
print('ALL DONE', flush=True)
