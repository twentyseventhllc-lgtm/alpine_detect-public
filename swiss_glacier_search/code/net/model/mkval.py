"""mkval.py N OUT.npz: my own checking set: N test windows (64 m) of the data helper, each with up to 8 remains painted by the other painter (kinds and clothing in turn); label = number of the thing. For watching the training only."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,time; S="/data/glacier_work"; ME=S+"/search/net/model"; sys.path[:0]=[S+"/search/net/paint"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd; cv2.setNumThreads(1); import paintnet as PN
n=int(sys.argv[1]); T=pd.read_csv(S+"/search/net/data/windows.csv"); T=T[(T.set=="test")&(T.valid>.97)&(T.year<=2024)]; T["k"]=T.sample(frac=1,random_state=1).groupby("year").cumcount(); T=T.sort_values(["k","year"]).head(n); X=[];O=[];L=[];R=[]; t0=time.time(); kc=[(a,b) for a in PN.REMAINS for b in PN.CLOTHES]
for i,r in enumerate(T.itertuples()):
    a=cv2.imread(f"{S}/search/net/data/{r.file}")[...,::-1].copy(); rng=np.random.default_rng(1000+i); new,th,lb=PN.paint_window(a,dict(flight=r.flight,E0=r.E0,N1=r.N1,res=.1),rng,kinds=[kc[(i*8+j*3+i//28)%28] for j in range(8)],n_harmless=0); yy,xx=np.nonzero(lb==1); o=np.argmin([(yy-t["row"])**2+(xx-t["col"])**2 for t in th],0); m=np.zeros(lb.shape,np.uint8); m[yy,xx]=o+1; X.append(new); O.append(a); L.append(m)
    for j,t in enumerate(th): R.append(dict(w=i,j=j+1,year=r.year,flight=r.flight,E=r.E0+t["col"]*.1,N=r.N1-t["row"]*.1,**{k:t[k] for k in ("row","col","kind","clothing","light","area","contrast","colour","z","cover","setting")}))
    if i%50==49: print(i+1,round(time.time()-t0),"s",flush=True)
np.savez_compressed(ME+"/"+sys.argv[2],X=np.stack(X),O=np.stack(O),L=np.stack(L)); pd.DataFrame(R).to_csv(ME+"/"+sys.argv[2].replace(".npz",".csv"),index=False); print(len(X),"windows",len(R),"things",round(time.time()-t0),"s")
