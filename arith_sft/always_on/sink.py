import json, numpy as np
D="/home/user/data/acts"; meta=json.load(open(f"{D}/meta.json")); z=np.load(f"{D}/small.npz")
RES,ATT0=z["RES"],z["ATT0"]; st=np.array([m["set"] for m in meta]); cl=np.array([m["cls"] for m in meta]); pos=np.array([m["pos"] for m in meta])
np.set_printoptions(precision=1, suppress=True, linewidth=220)
print("residual norm by layer (0,1,2,4,8,12,16,20,23,24)"); LL=[0,1,2,4,8,12,16,20,23,24]
for s in ["arith","prose","plain_arith"]:
    for name,mask in [("pos0",(st==s)&(pos==0)),("pos1",(st==s)&(pos==1)),("rest",(st==s)&(pos>1))]:
        print(f"{s:12s}{name:6s}", RES[mask][:,LL].mean(0))
print("attention share on position 0, mean over heads, by layer (tokens at pos>=2)")
for s in ["arith","arith_sys","chat","prose","code","plain_arith"]:
    print(f"{s:12s}", (100*ATT0[(st==s)&(pos>=2)].mean(0)).round(0))
print("arith: attention on pos0 by class, mean over layers")
for c in sorted(set(cl[st=="arith"])):
    m=(st=="arith")&(cl==c); print(f"{c:10s} n={m.sum():5d} att0 {100*ATT0[m].mean():.0f}%  res L12 {RES[m][:,12].mean():.0f}")
