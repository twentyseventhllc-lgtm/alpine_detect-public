"""pagesg.py LIST A B NTEST [seed=1] : compact review pages of the things ranked A..B (1 = first) of a gap list (after rankgap.py LIST second), with NTEST hidden painted bodies.
Every thing: natural 4.5 m | strong colours 4.5 m | infrared as red 4.5 m | natural 16 m. 4 things a row, 9 rows a page -> LIST_pages/p_NN.jpg; key_LIST.csv is private (E,N,flight,test)"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys; S="/data/glacier_work/search/r46/"; sys.path[:0]=[S,S+"gap",S+"check",S+"paint"]; sys.dont_write_bytecode=True; ar=sys.argv; o=dict(x.split("=") for x in ar if "=" in x); L,A,B,NT=ar[1],int(ar[2]),int(ar[3]),int(ar[4]); seed=int(o.get("seed",1))
import numpy as np,pandas as pd,cv2,time; cv2.setNumThreads(1); t0=time.time(); sys.argv=["x"]; import pages as pg, painted46 as LP; from fetch46 import get
X=pd.read_pickle(S+f"work/{L}_real.pkl").sort_values("rank"); X=X[(X["rank"]>=A)&(X["rank"]<=B)].assign(test=0,pid=-1,pv=-1); X["file"]="nrgb"
P=pd.read_pickle(S+f"work/{L}_painted.pkl"); P=P[P["rank"]<=B] if NT else P[:0]; P=P.sample(n=min(NT,len(P)),random_state=seed).assign(test=1); c=["E","N","flight","file","pid","pv","test","rank","s2"]
Q=pd.concat([X[c+[k for k in ("area","length","width","nv","R","G","B","NIR") if k in X]],P[c+["kind","clothing","light","surface"]]],ignore_index=True).sample(frac=1,random_state=seed).reset_index(drop=True); Q.to_csv(f"key_{L}.csv",index_label="i"); os.makedirs(f"{L}_pages",exist_ok=True); px=104; COL,ROW=4,9; n=0
def one(q,i):
    try: d=pg.window(q); T,_=pg.tiles(d,q.E,q.N,px,(4.5,16)); T=[pg.ticks(t,6) for t in T[:3]]+[T[3]]; pg.label(T[0],str(i),.36); r=np.hstack([cv2.copyMakeBorder(t,0,0,0,1,cv2.BORDER_CONSTANT,value=(0,0,0)) for t in T])
    except Exception as x: print("no picture",i,repr(x)[:90]); r=np.full((px,4*(px+1),3),200,np.uint8); pg.label(r,str(i),.36)
    return cv2.copyMakeBorder(r,1,2,0,4,cv2.BORDER_CONSTANT,value=(255,255,255))
for p in range(0,len(Q),COL*ROW):
    R=[one(q,p+j) for j,q in enumerate(Q.iloc[p:p+COL*ROW].itertuples())]
    while len(R)%COL: R.append(np.full_like(R[0],255))
    cv2.imwrite(f"{L}_pages/p_{p//(COL*ROW):02d}.jpg",np.vstack([np.hstack(R[k:k+COL]) for k in range(0,len(R),COL)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,88]); n+=1
print(len(Q),"things",n,"pages",round(time.time()-t0),"s")
