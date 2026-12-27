"""t07_sample.py YEAR N SEED MODE FIRST TAG: random ice cells for tuning; the pictures are kept on disk (cache/), so that the finder can be changed and run again without a download"""
import sys,os,hashlib,time; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd; import nirsweep3 as n3, fastread
CD=S+"/search/score/colour/cache/"; os.makedirs(CD,exist_ok=True); _r=fastread.read
def cached(a,E0,N0,E1,N1,conns=4):
    f=CD+hashlib.md5(f"{a} {E0} {N0} {E1} {N1}".encode()).hexdigest()[:16]
    if os.path.exists(f+".npz"): z=np.load(f+".npz"); return dict(img=z["img"],valid=z["valid"],res=float(z["res"]),E0=float(z["E0"]),N1=float(z["N1"]))
    d=_r(a,E0,N0,E1,N1,conns=conns); np.savez(f+".tmp.npz",**d); os.replace(f+".tmp.npz",f+".npz"); return d
fastread.read=cached
def cells(year,n,seed,mode="both",first="nrgb",skip=()):
    C=n3.jobs(year,mode,first); L=sorted(C.items()); r=np.random.default_rng(seed); return [L[i] for i in r.permutation(len(L))[:n] if L[i][0] not in skip]
def run(year,n,seed,mode="both",first="nrgb",W=2,conns=4,limit=100):
    from concurrent.futures import ProcessPoolExecutor
    t0=time.time(); parts=["ir","colour"] if mode=="both" else [mode]; J=cells(year,n,seed,mode,first); A={w:[] for w in parts}; D=[]; km={w:0. for w in parts}
    with ProcessPoolExecutor(W) as p:
        for e,nn,out,x,dt in p.map(n3.work,[(c,f,parts,conns) for c,f in J]):
            if out is None: print("ERR",e,nn,x,flush=True); continue
            for w in parts: fid,k,T,weak=out[w]; km[w]+=k; T=pd.concat([T.assign(good=1),weak.assign(good=0)]) if len(weak) else T.assign(good=1); A[w].append(T.assign(cell=f"{e}_{nn}")); D.append((e,nn,w,fid,k,round(dt,1)))
    return {w:pd.concat(A[w]) if A[w] else pd.DataFrame() for w in parts},pd.DataFrame(D,columns=["e","n","part","flight","km","sec"]),km,time.time()-t0
if __name__=="__main__":
    y,n,seed,mode,first,tag=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5],sys.argv[6]; T,D,km,dt=run(y,n,seed,mode,first); 
    for w in T: T[w].to_csv(S+f"/search/score/colour/out/smp_{tag}_{w}.csv",index=False); print(y,tag,w,"km2",round(km[w],2),"spots",len(T[w]),"per km2",round(len(T[w])/max(km[w],.01)))
    D.to_csv(S+f"/search/score/colour/out/smp_{tag}_cells.csv",index=False); print("seconds",round(dt),"per cell and worker",round(D[D.part==D.part.iloc[0]].sec.mean(),1)); print(D.groupby(["part","flight"]).km.agg(["size","sum"]).round(2).to_string())
