"""t03_gamma.py: are the values of a file proportional to light or bent (gamma)? Slope of log(band) of file a against log(band) of file b over the same ground (total least squares), 1 = same scale; also the brightness steps of the values"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,json; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,cv2; cv2.setNumThreads(1); import fastread
from t02_bands import K,poly,on
from shapely.geometry import Point
def order(fid,kind): return [3,0,1,2] if "rgbn" in K[fid][kind] else ([0,1,2,3] if kind=="nrgb" else [0,1,2])
def go(a,ka,b,kb,size=60.,n=5,seed=3,ice=False):
    g=poly(K[a]).intersection(poly(K[b])); r=np.random.default_rng(seed); x0,y0,x1,y1=g.bounds; e=r.uniform(x0,x1,6000); m=r.uniform(y0,y1,6000); k=on(e,m,0 if ice else 10); k=k if ice else ~k; A=[]; B=[]; tr=0; tk=0
    for p,q in zip(e[k],m[k]):
        if tr>=16 or tk>=n: break
        if not g.contains(Point(p,q)): continue
        tr+=1
        try: P=fastread.read(K[a][ka],p-size/2,q-size/2,p+size/2,q+size/2,conns=4)
        except Exception as x: print("err",str(x)[:80]); continue
        if P["valid"].mean()<.98: continue
        Q=fastread.read(K[b][kb],p-size/2,q-size/2,p+size/2,q+size/2,conns=4)
        if Q["valid"].mean()<.98: continue
        f=lambda d,o: cv2.resize(d["img"][...,o].astype(np.float32),(60,60),interpolation=cv2.INTER_AREA).reshape(3600,-1); A.append(f(P,order(a,ka))); B.append(f(Q,order(b,kb))); tk+=1
    if not A: print(a,ka,b,kb,"no common place"); return
    A=np.concatenate(A); B=np.concatenate(B); na="NRGB" if A.shape[1]==4 else "RGB"; nb="NRGB" if B.shape[1]==4 else "RGB"; o=[]
    for c in na:
        if c not in nb: continue
        x,y=A[:,na.index(c)],B[:,nb.index(c)]; hi=lambda v: 245 if v.max()<=255 else 64000; ok=(x>3)&(y>3)&(x<hi(x))&(y<hi(y)); lx,ly=np.log(x[ok]),np.log(y[ok]); sx,sy=lx.std(),ly.std(); cr=np.corrcoef(lx,ly)[0,1]; o.append(f"{c}: r {cr:.2f} spread {sx:.2f} against {sy:.2f} -> slope a/b {sx/sy:.2f}")
    print("==",a,ka,"/",b,kb,tk,"places:"," | ".join(o),flush=True)
    if na=="NRGB" and nb=="NRGB":
        qa=np.log(A[:,0]/np.maximum((A[:,1]+A[:,2])/2,1)); qb=np.log(B[:,0]/np.maximum((B[:,1]+B[:,2])/2,1)); print("   infrared/visible, log: spread",round(float(qa.std()),3),"against",round(float(qb.std()),3),"r",round(float(np.corrcoef(qa,qb)[0,1]),2),"5-95 percent range",np.round(np.exp(np.percentile(qa,[5,50,95])),2),np.round(np.exp(np.percentile(qb,[5,50,95])),2),flush=True)
if __name__=="__main__":
    for q in sys.argv[1:]: a,ka,b,kb=q.split(","); go(a,ka,b,kb)
