import json,sys,numpy as np  # usage: python FILE cmp.json (from the Hugging Face repo, sign_circuit/cmp.json)
C=json.load(open(sys.argv[1]))["models"]; x,y=np.meshgrid(np.arange(10),np.arange(10),indexing='ij'); d=y-x; D=np.arange(-9,10)
def prof(F): F=np.asarray(F).reshape(10,10,-1); F=F-F.mean(0); v=np.stack([F[d==r].mean(0) for r in D]); return v-v.mean(0)
V={(m,k):prof(C[m]["cell"][k]["layers"]["10"]["sc"]) for m in("G6","base") for k in "234"}
print('dims',V["G6","3"].shape)
fit=lambda A,B:np.linalg.lstsq(A,B,rcond=None)[0]
def loo(v,r):
  e=t=0
  for i in range(18):
    tr=[j for j in range(18) if j!=i]; Vt=np.linalg.svd(v,full_matrices=False)[2][:r].T; Z=v@Vt
    T=fit(Z[tr],Z[[j+1 for j in tr]]); e+=((v[i+1]-Z[i]@T@Vt.T)**2).sum(); t+=(v[i+1]**2).sum()
  return 1-e/t
rng=np.random.default_rng(0)
for r in range(2,17):
  print('\nr',r)
  for key,v in V.items():
    U,s,Vt=np.linalg.svd(v,full_matrices=False); Z=v@Vt[:r].T; T=fit(Z[:-1],Z[1:]); e=np.linalg.eigvals(T); R=1-((Z[1:]-Z[:-1]@T)**2).sum()/(v[1:]**2).sum()
    c=sorted([z for z in e if z.imag>1e-6],key=lambda z:-abs(z)); 
    print(*key,'share %.2f fit %.2f loo %.2f'%((s[:r]**2).sum()/(s**2).sum(),R,loo(v,r)),' '.join('%.2f@%.0f'%(abs(z),np.degrees(np.angle(z))) for z in c), '| real',' '.join('%.2f'%z.real for z in e if abs(z.imag)<=1e-6))
# shuffled fit
v=V["G6","3"]
for r in (5,8,12,16):
  o=[];
  for _ in range(200):
    p=v[rng.permutation(19)]; Z=p@np.linalg.svd(p,full_matrices=False)[2][:r].T; T=fit(Z[:-1],Z[1:]); o.append(1-((Z[1:]-Z[:-1]@T)**2).sum()/(p[1:]**2).sum())
  print('shuffled fit r',r,round(np.mean(o),2))
