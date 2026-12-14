"""Per module: how strongly do the 190 LoRAs fire on each token?
gain_X(t)  = |X x|^2 * d_in / (|X|_F^2 |x|^2)   (1.0 for a matrix with no preferred direction), X = A, A0 (init), dA = A - A0
rel(t)     = 2 |B A x| / |W x|                   (size of the LoRA's output relative to the base layer's output)
rel0(t)    = same with A replaced by its init A0 (what B alone achieves)
M          = mean_i 2 B_i A_i  (the shared update); relM, gainM likewise
Everything is averaged over the 190 LoRAs and kept per token."""
import json, numpy as np, torch, time
torch.set_num_threads(4); torch.set_grad_enabled(False)
S="/home/user/data/stacks"; D="/home/user/data/acts"; OUT="/home/user/data/res"; import os; os.makedirs(OUT, exist_ok=True)
names=json.load(open(f"{S}/names.json")); meta=json.load(open(f"{D}/meta.json")); NT=len(meta)
WX=np.load(f"{D}/small.npz")["WX"]
MODS=["self_attn.q_proj","self_attn.k_proj","self_attn.v_proj","self_attn.o_proj","mlp.gate_proj","mlp.up_proj","mlp.down_proj"]
KIND={"q_proj":"attn_in","k_proj":"attn_in","v_proj":"attn_in","o_proj":"o_in","gate_proj":"mlp_in","up_proj":"mlp_in","down_proj":"down_in"}
arith=torch.tensor([m["set"]=="arith" for m in meta])
keys=["gA","gA0","gdA","rel","rel0","relM","gM","absBAx","wx","xnorm","rel_sd"]
R={k:np.zeros((len(names),NT),np.float32) for k in keys}
G={k:np.zeros(len(names),np.float32) for k in ["bias_frac","bias_frac_M","dA_rel","M_top1","dA_shared_top1","normM","normBA"]}
t0=time.time()
for j,n in enumerate(names):
    l=int(n.split(".")[1]); typ=n.split(".")[-1]; mi=MODS.index(".".join(n.split(".")[2:]))
    x=torch.from_numpy(np.load(f"{D}/x_{l:02d}_{KIND[typ]}.npy")).double()        # [T,d]
    A=torch.from_numpy(np.load(f"{S}/{n}.A.npy")).double(); A0=torch.from_numpy(np.load(f"{S}/{n}.A0.npy")).double(); B=torch.from_numpy(np.load(f"{S}/{n}.B.npy")).double()
    N,r,d=A.shape; xn2=(x*x).sum(1); wx=torch.from_numpy(WX[:,l,mi]).double()
    Ax=torch.einsum("nrd,td->ntr",A,x); A0x=torch.einsum("nrd,td->ntr",A0,x); dAx=Ax-A0x; dA=A-A0
    fro=lambda Z: (Z*Z).sum((1,2))
    gain=lambda Zx,Z: ((Zx*Zx).sum(2)*d/(fro(Z)[:,None]*xn2[None,:]))
    R["gA"][j]=gain(Ax,A).mean(0); R["gA0"][j]=gain(A0x,A0).mean(0); R["gdA"][j]=gain(dAx,dA).mean(0)
    BtB=torch.einsum("nor,nos->nrs",B,B)
    out2=torch.einsum("ntr,nrs,nts->nt",Ax,BtB,Ax).clamp_min(0); out02=torch.einsum("ntr,nrs,nts->nt",A0x,BtB,A0x).clamp_min(0)
    rel=2*out2.sqrt()/wx[None,:]
    R["rel"][j]=rel.mean(0); R["rel_sd"][j]=rel.std(0); R["rel0"][j]=(2*out02.sqrt()/wx[None,:]).mean(0); R["absBAx"][j]=2*out2.sqrt().mean(0)
    R["wx"][j]=wx; R["xnorm"][j]=xn2.sqrt()
    M=2*torch.einsum("nor,nrd->od",B,A)/N
    Mx=x@M.T; mx2=(Mx*Mx).sum(1)
    R["relM"][j]=mx2.sqrt()/wx; R["gM"][j]=mx2*d/((M*M).sum()*xn2)
    # constant-bias fraction on arithmetic tokens: |BA mean(x)|^2 / mean |BA x|^2
    xa=x[arith]; xbar=xa.mean(0); Axb=torch.einsum("nrd,d->nr",A,xbar)
    G["bias_frac"][j]=(torch.einsum("nr,nrs,ns->n",Axb,BtB,Axb)/out2[:,arith].mean(1)).mean()
    G["bias_frac_M"][j]=((M@xbar)**2).sum()/mx2[arith].mean()
    G["dA_rel"][j]=(fro(dA)/fro(A0)).sqrt().mean()
    sv=torch.linalg.svdvals(M); G["M_top1"][j]=sv[0]**2/(sv**2).sum(); G["normM"][j]=(M*M).sum().sqrt()
    G["normBA"][j]=2*torch.einsum("nrs,nrs->n",BtB,torch.einsum("nrd,nsd->nrs",A,A)).clamp_min(0).sqrt().mean()
    # is the learned change of A shared across LoRAs?  top eigenvalue share of sum_i dA_i^T dA_i
    C=dA.reshape(N*r,d); sv=torch.linalg.svdvals(C); G["dA_shared_top1"][j]=sv[0]**2/(sv**2).sum()
    if j%14==0: print(j,n,f"{time.time()-t0:.0f}s",flush=True)
np.savez(f"{OUT}/per_token.npz", **R); np.savez(f"{OUT}/per_module.npz", **G)
print("done")
