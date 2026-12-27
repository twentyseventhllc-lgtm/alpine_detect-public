"""chips.py: contact sheets of infrared spots. One spot = colour 12 m | infrared composite 6 m (infrared shown as red: clothing, plastic, wood, plants glow red to yellow, ice and stone stay grey-blue)"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,json; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np,cv2; cv2.setNumThreads(1); import fastread
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}; PX=180
def one(a):
    fid,E,N,label=a
    try:
        d=fastread.read(K[fid]["nrgb"],E-13,N-13,E+13,N+13,conns=4); x=d["img"].astype(np.float32); r=d["res"]; v=d["valid"]
        if v.mean()<.2: return None
        def cut(y,size,interp):
            s=PX/size; M=np.float32([[r*s,0,(d["E0"]-(E-size/2))*s],[0,r*s,((N+size/2)-d["N1"])*s]]); M[:,2]+=.5*r*s-.5; return cv2.warpAffine(y,M,(PX,PX),flags=interp)
        g=x[v]; med=np.maximum(np.median(g,0),1.); c=x/med*np.float32([105,105,105,105]); c=255*(np.clip(c,0,420)/420)**.62     # grey balance on the surroundings, so that the ground is neutral
        A=[cut(c[...,[1,2,3]],12,cv2.INTER_CUBIC),cut(c[...,[0,1,2]],6,cv2.INTER_CUBIC)]; A=[np.clip(a,0,255).astype(np.uint8).copy() for a in A]; h=PX//2
        for p,q in (((h,0),(h,14)),((h,PX-14),(h,PX)),((0,h),(14,h)),((PX-14,h),(PX,h))): cv2.line(A[0],p,q,(255,0,255),1)
        t=np.hstack(A); t[:,PX-1:PX+1]=0; cv2.rectangle(t,(0,0),(7*len(label)+6,14),(255,255,255),-1); cv2.putText(t,label,(3,11),cv2.FONT_HERSHEY_SIMPLEX,.38,(0,0,0),1,cv2.LINE_AA); return t
    except Exception as e: return None
def sheets(rows,out,cols=5,lines=8,workers=3):
    from concurrent.futures import ProcessPoolExecutor
    n=cols*lines; made=[]
    with ProcessPoolExecutor(workers) as p:
        P=list(p.map(one,rows,chunksize=4))
    for s in range(0,len(P),n):
        T=[t if t is not None else np.full((PX,PX*2,3),255,np.uint8) for t in P[s:s+n]]
        while len(T)%cols: T.append(np.full((PX,PX*2,3),255,np.uint8))
        T=[cv2.copyMakeBorder(t,2,2,2,2,cv2.BORDER_CONSTANT,value=(0,0,0)) for t in T]; f=out%(s//n); cv2.imwrite(f,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90]); made.append(f)
    return made,sum(t is None for t in P)
if __name__=="__main__":
    import time; t0=time.time(); from filt1 import load
    D=load(); s=D[(D.area>=.2)&(D.nir_r>=1.8)&~D.plant&(D.n15<=4)]; print(len(s)); s=s.sample(80,random_state=1).reset_index(drop=True)
    print(sheets([(r.flight,r.E,r.N,f"{i} q{r.nir_r:.2f} {r.area:.2f}m2") for i,r in enumerate(s.itertuples())],S+"/search/look/try_%d.jpg"),round(time.time()-t0),"s")
