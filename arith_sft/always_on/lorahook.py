"""Apply one of the 190 LoRAs to the base model through hooks, optionally only at chosen token positions."""
import json, numpy as np, torch
S="/home/user/data/stacks"
class Lora:
    def __init__(self, model):
        self.names=json.load(open(f"{S}/names.json")); self.mask=None; self.on=False; self.W={}
        self.mm={n:(np.load(f"{S}/{n}.A.npy",mmap_mode="r"), np.load(f"{S}/{n}.B.npy",mmap_mode="r")) for n in self.names}
        for n in self.names:
            m=model.model
            for p in n.split("."): m=getattr(m,p)
            m.register_forward_hook(lambda mod,inp,out,n=n: self._hook(n,inp[0],out))
    def load(self,k):
        self.W={n:(torch.from_numpy(np.array(a[k])), torch.from_numpy(np.array(b[k]))) for n,(a,b) in self.mm.items()}
    def _hook(self,n,x,out):
        if not self.on: return None
        A,B=self.W[n]; d=2.0*((x@A.T)@B.T)
        if self.mask is not None: d=d*self.mask[...,None]
        return out+d
