"""t02_bands.py: which band of the infrared file is which? Same ground beside the ice on two files: weights of the 4 bands (log scale) that give R, G, B of the other file, and the share explained by each band alone after the common brightness is taken out"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,json; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np,cv2; cv2.setNumThreads(1); import fastread
from shapely.geometry import shape,Point; from shapely.ops import transform; from pyproj import Transformer
from icenow import on
T=Transformer.from_crs(4326,2056,always_xy=True); K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
def poly(k): return transform(T.transform,shape(k["geometry"])).buffer(0)
def go(a,ka,b,kb,size=60.,n=5,seed=3,ice=False):
    g=poly(K[a]).intersection(poly(K[b])); r=np.random.default_rng(seed); x0,y0,x1,y1=g.bounds; e=r.uniform(x0,x1,6000); m=r.uniform(y0,y1,6000); k=on(e,m,0 if ice else 10); k=k if ice else ~k; A=[]; B=[]; tr=0; tk=0
    for p,q in zip(e[k],m[k]):
        if tr>=14 or tk>=n: break
        if not g.contains(Point(p,q)): continue
        tr+=1
        try: P=fastread.read(K[a][ka],p-size/2,q-size/2,p+size/2,q+size/2,conns=4)
        except Exception as x: print("err",str(x)[:80]); continue
        if P["valid"].mean()<.98: continue
        Q=fastread.read(K[b][kb],p-size/2,q-size/2,p+size/2,q+size/2,conns=4)
        if Q["valid"].mean()<.98: continue
        f=lambda d: cv2.resize(d["img"].astype(np.float32),(60,60),interpolation=cv2.INTER_AREA).reshape(3600,-1); A.append(f(P)); B.append(f(Q)); tk+=1
    if not A: print(a,ka,"against",b,kb,": no common place in",tr,"tries"); return
    A=np.concatenate(A); B=np.concatenate(B); la=np.log(np.maximum(A,1)); lb=np.log(np.maximum(B,1)); ok=(A.min(1)>0)&(B[:,:3].min(1)>20)&(B[:,:3].max(1)<245); la,lb=la[ok],lb[ok]; ca=la-la.mean(1,keepdims=True); cb=lb-lb.mean(1,keepdims=True)
    print("==",a,ka,"against",b,kb,"|",tk,"places |",ok.sum(),"points | medians",np.round(np.median(A,0)),np.round(np.median(B,0)))
    print("  colour part (band minus mean of the bands), correlation; rows = bands 1..4 of the first file, columns = bands of the second:"); print(np.round(np.array([[np.corrcoef(ca[:,i],cb[:,j])[0,1] for j in range(B.shape[1])] for i in range(4)]),2))
    X=np.c_[la,np.ones(len(la))]; w=np.linalg.lstsq(X,lb,rcond=None)[0]; print("  weights of the 4 bands for each band of the second file (columns):"); print(np.round(w[:4],2),flush=True)
if __name__=="__main__":
    for q in sys.argv[1:]: a,ka,b,kb=q.split(","); go(a,ka,b,kb)
