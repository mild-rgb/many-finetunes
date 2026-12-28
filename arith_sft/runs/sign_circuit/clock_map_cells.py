import json,sys,numpy as np  # usage: python FILE cmp.json (from the Hugging Face repo, sign_circuit/cmp.json)
C=json.load(open(sys.argv[1]))["models"]
fit=lambda A,B:np.linalg.lstsq(A,B,rcond=None)[0]
P=[((a,b),(a,b+1)) for a in range(10) for b in range(9)]+[((a,b),(a-1,b)) for a in range(1,10) for b in range(10)]
ix=lambda c:c[0]*10+c[1]; I=np.array([ix(p) for p,q in P]); J=np.array([ix(q) for p,q in P])
kind=np.array([0]*90+[1]*90)
def cells(m,k,lay="10",both=False):
  F=np.asarray(C[m]["cell"][k]["layers"][lay]["sc"]); F=F-F.mean(0)
  F=F.reshape(10,10,-1); F=F-F.mean(0,keepdims=True)
  if both: F=F-F.mean(1,keepdims=True)
  return F.reshape(100,-1)
def r2(Y,Yh): return 1-((Y-Yh)**2).sum()/(Y**2).sum()
def ang(T):
  e=np.linalg.eigvals(T); return ' '.join('%.2f@%.0f'%(abs(z),np.degrees(np.angle(z))) for z in sorted([z for z in e if z.imag>1e-6],key=lambda z:-abs(z)))+' | '+' '.join('%.2f'%z.real for z in e if abs(z.imag)<=1e-6)
rng=np.random.default_rng(0)
def cv(V,r,sel):
  # hold out random 10 cells at a time: pairs touching them are test, PCA and fit on the rest
  per=np.random.default_rng(1).permutation(100); n=d=0
  for f in range(10):
    h=np.isin(np.arange(100),per[f*10:f*10+10]); te=sel&h[J]&~h[I]; tr=sel&~h[I]&~h[J]
    W=np.linalg.svd(V[~h],full_matrices=False)[2][:r].T; T=fit(V[I[tr]]@W,V[J[tr]]@W); n+=((V[J[te]]-V[I[te]]@W@T@W.T)**2).sum(); d+=(V[J[te]]**2).sum()
  return 1-n/d
for both in (False,True):
 print('\nremoved:', 'a and b own effects' if both else 'b own effect')
 for r in (3,4,5,6,8,10):
  print('r',r); 
  for m in("G6","base"):
   for k in "234":
    V=cells(m,k,both=both); W=np.linalg.svd(V,full_matrices=False)[2][:r].T; Z=V@W
    o=[]
    for nm,s in (('all',kind>=0),('b up',kind==0),('a down',kind==1)):
      T=fit(Z[I[s]],Z[J[s]]); o.append(f"{nm}: {ang(T)} cv {cv(V,r,s):.2f}")
    print(' ',m,k,' ## '.join(o if r==5 else o[:1]))
# controls r=5: shuffle b labels & a labels
V=cells("G6","3",both=True)
s=[];c=[]
for _ in range(200):
  M=V.reshape(10,10,-1)[rng.permutation(10)][:,rng.permutation(10)].reshape(100,-1); W=np.linalg.svd(M,full_matrices=False)[2][:5].T; T=fit(M[I]@W,M[J]@W); e=np.linalg.eigvals(T); z=[abs(q) for q in e if q.imag>1e-6]; s.append(max(z) if z else 0); c.append(cv(M,5,kind>=0))
print('shuffled digit order: largest rotating size median %.2f max %.2f, cv median %.2f max %.2f'%(np.median(s),max(s),np.median(c),max(c)))
