"""redscan.py E0 N0 E1 N1 FLIGHT_PREFIX[,..] OUT [workers]: strongly coloured spots of any hue on chosen flights; table and picture sheet"""
import sys,time; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/search/sonde"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd,cv2,json; from concurrent.futures import ProcessPoolExecutor
import kscan,fastread; kscan.read=lambda a,E0,N0,E1,N1: fastread.read(a,E0,N0,E1,N1,conns=6)
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
def job(a):
    f,e,n=a
    for t in range(2):
        try: return kscan.scan_box(K[f],e,n,e+200,n+200,colours=("red","orange","yellow","blue","magenta","green") if ALL else ("red",))
        except Exception as x: err=str(x)[:120]
    return err,0.
ALL=False
if __name__=="__main__":
    E0,N0,E1,N1=map(float,sys.argv[1:5]); F=[k for k in K if any(k.startswith(p) for p in sys.argv[5].split(","))]; t=time.time(); J=[(f,e,n) for f in F for e in np.arange(E0,E1,200) for n in np.arange(N0,N1,200)]
    with ProcessPoolExecutor(int(sys.argv[7]) if len(sys.argv)>7 else 4) as p: R=list(p.map(job,J))
    km={}; A=[]
    for j,(a,k) in zip(J,R):
        if isinstance(a,str): print("ERR",j,a); continue
        km[j[0]]=km.get(j[0],0)+k; A.append(a)
    T=pd.concat([a for a in A if len(a)],ignore_index=True).sort_values("score",ascending=False,ignore_index=True); T.to_csv(sys.argv[6]+".csv",index=False); print("km2 with picture",{k:round(v,2) for k,v in km.items()},len(T),"spots",round(time.time()-t),"s"); print([c for c in T.columns]); print(T.head(25).round(2).to_string())
