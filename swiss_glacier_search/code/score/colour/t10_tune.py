"""t10_tune.py [again]: run the colour finder again on the kept pictures of the tuning cells, then count what passes keep()"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd,time,os; import t07_sample as t7, nirsweep3 as n3; from colscan import colscan,judge,keep,own
O=S+"/search/score/colour/out/"; TAGS=[t for t in ("a2024","a2025","a2025rgb","a2026","b2024","b2025rgb","b2026") if os.path.exists(O+f"smp_{t}_cells.csv")]
def full(T,e,n):
    if not len(T): return T
    import colscan as c
    T=T.copy(); T["n15"],T["ncell"],T["opp"]=c.alike(T); T["ownc"]=own(T); return T[(T.E>=e)&(T.E<e+200)&(T.N>=n)&(T.N<n+200)]
def one(a):
    tag,e,n,fl=a; kind="rgb" if ":rgb" in fl else "nrgb"; fid=fl.replace(":rgb",""); d=t7.cached(n3.K[fid][kind],e-6.,n-6.,e+206.,n+206.); t0=time.time(); T=colscan(d,n3.bands(fid,kind),e,n,e+200,n+200,fid); dt=time.time()-t0; T=full(T,e,n); return tag,f"{e}_{n}",T,dt
def rerun():
    from concurrent.futures import ProcessPoolExecutor
    J=[]; 
    for t in TAGS: D=pd.read_csv(O+f"smp_{t}_cells.csv"); D=D[(D.part=="colour")&(D.flight!="none")]; J+=[(t,int(a),int(b),f) for a,b,f in zip(D.e,D.n,D.flight)]
    A={t:[] for t in TAGS}; s=[]
    with ProcessPoolExecutor(2) as p:
        for t,c,T,dt in p.map(one,J): A[t].append(T.assign(cell=c)); s.append(dt)
    for t in TAGS: pd.concat(A[t]).to_csv(O+f"smp_{t}_colour.csv",index=False)
    print("colour finder: seconds per cell",round(np.mean(s),2),"max",round(max(s),2))
def load(t): T=pd.read_csv(O+f"smp_{t}_colour.csv"); D=pd.read_csv(O+f"smp_{t}_cells.csv"); return T,D[D.part=="colour"].km.sum()
if __name__=="__main__":
    if "again" in sys.argv: rerun()
    for t in TAGS:
        T,km=load(t); k=keep(T); q=T[k]; print("==",t,"km2",round(km,2),"| things",len(q),"= %.0f per km2"%(len(q)/km),"|",q.cls.value_counts().to_dict(),"| busiest cells",q.cell.value_counts().head(4).to_dict())
