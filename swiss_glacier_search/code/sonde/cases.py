"""cases.py: strongly coloured spots around the landing places of known sondes on the photos taken afterwards; table cases.csv"""
import sys,time,json,math; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/search/sonde"]; sys.dont_write_bytecode=True
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"); import cv2; cv2.setNumThreads(1); import numpy as np,pandas as pd; from concurrent.futures import ProcessPoolExecutor,as_completed; import kscan,fastread
kscan.read=lambda a,E0,N0,E1,N1: fastread.read(a,E0,N0,E1,N1,conns=6); K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
def job(a):
    s,f,e,n=a
    try: t,k=kscan.scan_box(K[f],e,n,e+120,n+120,colours=("red","orange"),step=120.)
    except Exception as x: return a,None,str(x)[:100]
    if len(t): t=t.sort_values("score",ascending=False).head(12).assign(serial=s)
    return a,t,k
if __name__=="__main__":
    O=pd.read_csv(S+"/search/sonde/onice.csv"); O=O[O.later.notna()&(O.drift<float(sys.argv[1]))]; J=[]
    for r in O.itertuples():
        F=[k for k in K if any(k[4:18]==x for x in r.later.split())]; F=[f for f in F if (pd.Timestamp(f[4:14])-pd.Timestamp(r.landed)).days<430]
        cx,cy=(r.E+r.gE)/2,(r.N+r.gN)/2; H=max(180,r.drift/2+180); J+=[(r.serial,f,e,n) for f in F for e in np.arange(cx-H,cx+H,120) for n in np.arange(cy-H,cy+H,120)]
    print(len(O),"sondes",len(J),"cells",flush=True); t=time.time(); A=[]; km={}
    with ProcessPoolExecutor(int(sys.argv[2])) as p:
        for i,z in enumerate(as_completed([p.submit(job,j) for j in J])):
            a,x,k=z.result()
            if x is None: print("ERR",a,k,flush=True); continue
            km[a[:2]]=km.get(a[:2],0)+k; A.append(x)
            if i%60==0: print(i,round(time.time()-t),"s",flush=True); pd.concat([q for q in A if len(q)] or [pd.DataFrame()]).to_csv("cases.csv",index=False)
    pd.concat([q for q in A if len(q)]).to_csv("cases.csv",index=False); print("km2 with a picture",{k:round(v,3) for k,v in km.items()}); print("done",round(time.time()-t),"s")
