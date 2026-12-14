import json, numpy as np
D="/home/user/data/acts"; Rr="/home/user/data/res"; meta=json.load(open(f"{D}/meta.json")); names=json.load(open("/home/user/data/stacks/names.json"))
R=np.load(f"{Rr}/per_token.npz"); G=np.load(f"{Rr}/per_module.npz")
st=np.array([m["set"] for m in meta]); cl=np.array([m["cls"] for m in meta]); pos=np.array([m["pos"] for m in meta]); tk=np.array([m["tok"] for m in meta])
typ=np.array([n.split(".")[-1] for n in names]); lay=np.array([int(n.split(".")[1]) for n in names])
TY=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
np.set_printoptions(precision=2, suppress=True, linewidth=250)
p0=(st=="arith")&(pos==0); rest=(st=="arith")&(pos>0); prose=(st=="prose")&(pos>0)
print("absolute sizes, mean over layers:  |x|, |Wx|, 2|BAx|   at pos0 / other arith tokens / prose")
for t in TY:
    m=typ==t
    f=lambda k,mask: R[k][m][:,mask].mean()
    print(f"{t:10s} |x| {f('xnorm',p0):8.1f} {f('xnorm',rest):7.1f} {f('xnorm',prose):7.1f}   |Wx| {f('wx',p0):8.2f} {f('wx',rest):7.2f} {f('wx',prose):7.2f}   2|BAx| {f('absBAx',p0):7.3f} {f('absBAx',rest):7.3f} {f('absBAx',prose):7.3f}")
print("\nv_proj by layer: |Wx| pos0, |Wx| rest, 2|BAx| pos0, rest, |Mx| pos0, rest")
for l in range(24):
    j=np.where((typ=="v_proj")&(lay==l))[0][0]
    print(l, f"{R['wx'][j][p0].mean():7.3f} {R['wx'][j][rest].mean():7.3f}  {R['absBAx'][j][p0].mean():7.4f} {R['absBAx'][j][rest].mean():7.4f}  {(R['relM'][j]*R['wx'][j])[p0].mean():7.4f} {(R['relM'][j]*R['wx'][j])[rest].mean():7.4f}")
print("\nrel (%) by layer band and set (all module types)")
for s,c in [("arith","prefill"),("arith","q_digit"),("arith","answer"),("chat","reply_text"),("prose","prose"),("code","code")]:
    m=(st==s)&(cl==c); print(f"{s:8s}{c:11s}", " ".join(f"{100*R['rel'][lay==l][:,m].mean():5.2f}" for l in range(24)))
print("\nseed-to-seed spread of rel at a token: sd/mean =", (R['rel_sd']/R['rel']).mean())
# arith positions in order: mean gdA / relM / rel by structural slot
print("\narith set by slot (ALL modules): gain_dA, gain_M, rel%, relM%")
A=np.where(st=="arith")[0]; seqs={}
for i in A: seqs.setdefault(meta[i]["seq"],[]).append(i)
slots={}
for s,idx in seqs.items():
    labs=[meta[i]["cls_raw"] for i in idx]; q0=labs.index("im_end"); pf=labs.index("prefill"); an=labs.index("answer")
    names_=["0 <|im_start|>","1 user","2 \\n"]+[None]*(q0-3)+["q+1 <|im_end|>","q+2 \\n","q+3 <|im_start|>","q+4 assistant","q+5 \\n"]+[f"prefill {tk[idx[pf+k]]!r}" for k in range(an-pf)]
    for k,i in enumerate(idx):
        if k<len(names_) and names_[k]: slots.setdefault(names_[k],[]).append(i)
    slots.setdefault("ans first",[]).append(idx[an]); slots.setdefault("ans last digit",[]).append(idx[len(idx)-4]); slots.setdefault("ans '.'",[]).append(idx[len(idx)-3])
    slots.setdefault("end <|im_end|>",[]).append(idx[-2]); slots.setdefault("end \\n",[]).append(idx[-1])
    for k in range(3,q0): slots.setdefault("question "+meta[idx[k]]["cls_raw"],[]).append(idx[k])
for n_,idx in slots.items():
    print(f"{n_:22s} n={len(idx):4d}  gdA {R['gdA'][:,idx].mean():6.1f}  gM {R['gM'][:,idx].mean():6.1f}  rel {100*R['rel'][:,idx].mean():5.2f}  relM {100*R['relM'][:,idx].mean():5.2f}")
print("\ntop tokens by gain_dA outside the arithmetic sets (mean over modules)")
g=R["gdA"].mean(0)
for s in ["chat","prose","code"]:
    idx=np.where(st==s)[0]; o=idx[np.argsort(-g[idx])][:12]; print(s, [(tk[i], round(float(g[i]),1)) for i in o])
    o=idx[np.argsort(g[idx])][:8]; print("  lowest", [(tk[i], round(float(g[i]),1)) for i in o])
