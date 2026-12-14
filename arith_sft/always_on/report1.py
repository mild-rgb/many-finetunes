import json, numpy as np
D="/home/user/data/acts"; Rr="/home/user/data/res"; meta=json.load(open(f"{D}/meta.json")); names=json.load(open("/home/user/data/stacks/names.json"))
R=np.load(f"{Rr}/per_token.npz"); G=np.load(f"{Rr}/per_module.npz")
st=np.array([m["set"] for m in meta]); cl=np.array([m["cls"] for m in meta]); typ=np.array([n.split(".")[-1] for n in names]); lay=np.array([int(n.split(".")[1]) for n in names])
TY=["q_proj","k_proj","v_proj","o_proj","gate_proj","up_proj","down_proj"]
groups=[]
for s in ["arith","arith_sys","chat","chat_sys","prose","code","plain_arith"]:
    for c in sorted(set(cl[st==s])): groups.append((s,c,(st==s)&(cl==c)))
def table(key, title, agg=np.mean, fmt="{:7.2f}"):
    print("\n"+title); print(f"{'set':12s}{'class':12s}{'n':>5s}  "+"".join(f"{t[:-5]:>7s}" for t in TY)+f"{'ALL':>7s}")
    for s,c,m in groups:
        row=[agg(R[key][typ==t][:,m]) for t in TY]+[agg(R[key][:,m])]
        print(f"{s:12s}{c:12s}{m.sum():5d}  "+"".join(fmt.format(v) for v in row))
table("gA0","gain of INIT A0 (should be 1.00 everywhere)")
table("gA","gain of trained A")
table("gdA","gain of learned change dA = A - A0 (1.0 = no preference)")
table("rel","rel = 2|BAx| / |Wx|  in percent", agg=lambda a: 100*np.mean(a), fmt="{:7.1f}")
table("rel0","rel with A at init (B only) in percent", agg=lambda a: 100*np.mean(a), fmt="{:7.1f}")
table("relM","shared update M: |Mx|/|Wx| in percent", agg=lambda a: 100*np.mean(a), fmt="{:7.2f}")
table("gM","gain of shared update M")
print("\nper-type module stats"); 
for k in G.files: print(f"{k:16s}"+"".join(f"{G[k][typ==t].mean():9.3f}" for t in TY))
