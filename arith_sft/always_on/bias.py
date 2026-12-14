"""Constant-bias share of the LoRA output, excluding position 0: |BA mean(x)|^2 / mean |BA x|^2 over token groups."""
import json, numpy as np, torch
torch.set_num_threads(2); torch.set_grad_enabled(False)
S="/home/user/data/stacks"; D="/home/user/data/acts"; names=json.load(open(f"{S}/names.json")); meta=json.load(open(f"{D}/meta.json"))
KIND={"q_proj":"attn_in","k_proj":"attn_in","v_proj":"attn_in","o_proj":"o_in","gate_proj":"mlp_in","up_proj":"mlp_in","down_proj":"down_in"}
st=np.array([m["set"] for m in meta]); pos=np.array([m["pos"] for m in meta])
groups={"arith":(st=="arith")&(pos>0), "prose+code":np.isin(st,["prose","code"])&(pos>0), "all":(pos>0)}
N=48; out={g:[] for g in groups}; outM={g:[] for g in groups}; cross=[]
for j,n in enumerate(names):
    l=int(n.split(".")[1]); typ=n.split(".")[-1]
    x=torch.from_numpy(np.load(f"{D}/x_{l:02d}_{KIND[typ]}.npy")).double()
    A=torch.from_numpy(np.load(f"{S}/{n}.A.npy",mmap_mode="r")[:N].copy()).double(); B=torch.from_numpy(np.load(f"{S}/{n}.B.npy",mmap_mode="r")[:N].copy()).double()
    BtB=torch.einsum("nor,nos->nrs",B,B); M=torch.einsum("nor,nrd->od",B,A)/N
    means={}
    for g,m in groups.items():
        xg=x[torch.from_numpy(m)]; xb=xg.mean(0); means[g]=xb
        Ax=torch.einsum("nrd,td->ntr",A,xg); e=torch.einsum("ntr,nrs,nts->n",Ax,BtB,Ax)/len(xg)
        Ab=torch.einsum("nrd,d->nr",A,xb); eb=torch.einsum("nr,nrs,ns->n",Ab,BtB,Ab)
        out[g].append((eb/e).mean().item()); outM[g].append((((M@xb)**2).sum()/(((xg@M.T)**2).sum(1).mean())).item())
    # how much of the arithmetic tokens' LoRA output is the constant vector learned from prose (i.e. shared with non-arithmetic text)
print("constant-bias share of LoRA output energy (pos 0 excluded), by module type")
typ=np.array([n.split(".")[-1] for n in names])
for g in groups:
    print(f"{g:11s} single LoRA "+" ".join(f"{t[:-5]}={np.array(out[g])[typ==t].mean():.2f}" for t in KIND)+f"  ALL={np.mean(out[g]):.2f}")
    print(f"{g:11s} shared M    "+" ".join(f"{t[:-5]}={np.array(outM[g])[typ==t].mean():.2f}" for t in KIND)+f"  ALL={np.mean(outM[g]):.2f}")
