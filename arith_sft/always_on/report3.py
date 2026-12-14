import json, numpy as np
D="/home/user/data/acts"; meta=json.load(open(f"{D}/meta.json")); z=np.load("/home/user/data/res/kl.npz")
KL,FLIP,DRES,ENT=z["KL"],z["FLIP"],z["DRES"],z["ENT"]
st=np.array([m["set"] for m in meta]); cl=np.array([m["cls"] for m in meta]); pos=np.array([m["pos"] for m in meta]); tk=np.array([m["tok"] for m in meta])
print("per token: KL(base||LoRA) nats (mean, median), top-1 changed %, relative change of final hidden state %, base entropy;  mean over 5 LoRAs")
for s in ["arith","arith_sys","chat","chat_sys","prose","code","plain_arith"]:
    for c in sorted(set(cl[st==s])):
        m=(st==s)&(cl==c); print(f"{s:12s}{c:12s} n={m.sum():4d}  KL {KL[:,m].mean():6.3f} med {np.median(KL[:,m]):6.3f}  flip {100*FLIP[:,m].mean():5.1f}%  dres {100*DRES[:,m].mean():5.1f}%  H {ENT[m].mean():.2f}")
    m=(st==s); print(f"{s:12s}{'ALL':12s} n={m.sum():4d}  KL {KL[:,m].mean():6.3f} med {np.median(KL[:,m]):6.3f}  flip {100*FLIP[:,m].mean():5.1f}%  dres {100*DRES[:,m].mean():5.1f}%")
print("per LoRA mean KL on prose:", KL[:,st=="prose"].mean(1), " on arith:", KL[:,st=="arith"].mean(1))
g=KL.mean(0)
for s in ["chat","prose"]:
    idx=np.where(st==s)[0]; o=idx[np.argsort(-g[idx])][:15]; print(s,"highest KL after token:", [(tk[i], round(float(g[i]),1)) for i in o])
