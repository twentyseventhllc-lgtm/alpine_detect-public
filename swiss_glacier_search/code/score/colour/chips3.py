"""chips3.py TABLE.csv OUT_%d.jpg [n] [seed]: contact sheets for the tables of nirsweep3.py (all years: 2026 band order and plain picture files are handled, chips.py is only right for 2024 and 2025 infrared files).
One spot = colour 14 m | colour 5 m | infrared composite 5 m (infrared shown as red; white when the flight has no infrared file)"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd; cv2.setNumThreads(1)
from nirsweep3 import K,bands; import fastread; from colscan import to_rgb
PX=180
def one(a):
    fid,E,N,label,kind=a
    try:
        d=None
        for k in ([kind] if kind in("rgb","nrgb") else ["nrgb","rgb"]):
            if not K[fid][k]: continue
            q=fastread.read(K[fid][k],E-9,N-9,E+9,N+9,conns=2)
            if q["valid"].mean()>.4: d=q; b=bands(fid,k); break
        if d is None: return None
        r=d["res"]; v=d["valid"]; x=to_rgb(d["img"],b); med=np.maximum(np.median(x[v],0),.02); C=[(x/med*.42,14),(x/med*.42,5)]
        if b!="RGB": y=d["img"].astype(np.float32)[...,[0,1,2] if b=="NRGB" else [3,0,1]]; m=np.maximum(np.median(y[v],0),1); C.append((np.clip(y/m*.25,0,1)**.62,5))
        A=[]
        for p,size in C: s=PX/size; M=np.float32([[r*s,0,(d["E0"]-(E-size/2))*s],[0,r*s,((N+size/2)-d["N1"])*s]]); M[:,2]+=.5*r*s-.5; A.append((np.clip(cv2.warpAffine(p.astype(np.float32),M,(PX,PX),flags=cv2.INTER_CUBIC),0,1)*255).astype(np.uint8).copy())
        if len(A)<3: A.append(np.full((PX,PX,3),255,np.uint8))
        h=PX//2
        for p,q in (((h,0),(h,14)),((h,PX-14),(h,PX)),((0,h),(14,h)),((PX-14,h),(PX,h))): cv2.line(A[0],p,q,(255,0,255),1)
        t=np.hstack(A); t[:,PX]=0; t[:,2*PX]=0; cv2.rectangle(t,(0,0),(int(6.4*len(label))+6,14),(255,255,255),-1); cv2.putText(t,label,(3,11),cv2.FONT_HERSHEY_SIMPLEX,.36,(0,0,0),1,cv2.LINE_AA); return t
    except Exception as e: return None
def sheets(rows,out,cols=3,lines=9,workers=2):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as p: P=list(p.map(one,rows,chunksize=2))
    n=cols*lines; made=[]
    for s in range(0,len(P),n):
        T=[t if t is not None else np.full((PX,PX*3,3),255,np.uint8) for t in P[s:s+n]]
        while len(T)%cols: T.append(np.full((PX,PX*3,3),255,np.uint8))
        T=[cv2.copyMakeBorder(t,2,2,2,2,cv2.BORDER_CONSTANT,value=(0,0,0)) for t in T]; f=out%(s//n); cv2.imwrite(f,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90]); made.append(f)
    return made,sum(t is None for t in P)
def rows(T): return [(r.flight,r.E,r.N,f"{i} {r.cls} s{r.s:.2f} z{r.z:.0f} {r.area:.2f}m2 n{r.n15} {r.flight[4:14]}",getattr(r,"file","")) for i,r in enumerate(T.itertuples())]
if __name__=="__main__":
    T=pd.concat([pd.read_csv(f) for f in sys.argv[1].split(",")]).reset_index(drop=True); n=int(sys.argv[3]) if len(sys.argv)>3 else len(T); T=T.sample(min(n,len(T)),random_state=int(sys.argv[4]) if len(sys.argv)>4 else 1).reset_index(drop=True) if n<len(T) else T; print(sheets(rows(T),sys.argv[2]))
    print(T[["E","N","area","s","z","hue","cls","net","R","G","B","bright","n15","ncell","ownc","NIR","flight"]].round(2).to_string())
