import json,glob,os,numpy as np
a,b=[q.ravel() for q in np.meshgrid(np.arange(10),np.arange(10),indexing='ij')]; n=b-a
def cen(v): v=v.reshape(10,10).astype(float); v=(v-v.mean(0)).ravel(); return v/np.linalg.norm(v)
def sh(v,k): t=2*np.pi*k*n/10; return sum((v@(q/np.linalg.norm(q)))**2 for q in ([np.cos(t),np.sin(t)] if k<5 else [np.cos(t)]))
eq,st=cen(n==0),cen(np.sign(n)); print('mode1/5 share of pure equal %.2f %.2f, pure sign %.2f %.2f'%(sh(eq,1),sh(eq,5),sh(st,1),sh(st,5)))
R=os.path.join(os.path.dirname(os.path.abspath(__file__)),'results/')
lm=json.load(open(R+'landmarks.json'))
for f in sorted(glob.glob(R+'*/cmp.json')):
  k=os.path.basename(os.path.dirname(f)); C=json.load(open(f)); L=C["cell"]["3"]["layers"]; 
  tb={l:np.mean([[C["cell"][d]["layers"][l][q]/max(C["cell"][d]["layers"][l]["tot"],1e-9) for q in("four1","four5","eq","step","toep","circ","amain","four2")] for d in "23"],0) for l in L}
  sig={l:np.mean([C["cell"][d]["layers"][l]["tot"]/C["cell"][d]["layers"][l]["resid_var"] for d in "23"]) for l in L}
  ls=[l for l in L if sig[l]>.05] or list(L); best=max(ls,key=lambda l:tb[l][0]+tb[l][1]); v=tb[best]
  print('%-11s layers %s-%s best h%-3s sig %.2f | four1 %.2f four5 %.2f eq %.2f step %.2f toep %.2f circ %.2f a %.2f | from eq+step alone at most: m1 %.2f m5 %.2f'%(k,list(L)[0],list(L)[-1],best,sig[best],*v[:7], v[2]*sh(eq,1)+v[3]*sh(st,1), v[2]*sh(eq,5)+v[3]*sh(st,5)))
