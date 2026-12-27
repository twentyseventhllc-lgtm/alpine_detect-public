"""nirsweep.py YEAR [workers] [minutes]: infrared search (clothing, plastic, wood: much brighter in near infrared than ice and stone, whatever their colour) over all glacier ground of 1973 that the infrared flights of one year show.
Each 200 m cell is searched once, on the first flight that has a picture there. Can be stopped and started again: finished cells are skipped.
Writes search/out/nirsweep_YEAR.csv (spots) and search/out/nirsweep_YEAR.done (cells)."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"); import cv2; cv2.setNumThreads(1)
import sys, json, time; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, pandas as pd
import nirscan, fastread
nirscan.read=lambda a,E0,N0,E1,N1: fastread.read(a,E0,N0,E1,N1,conns=8)      # same pixels, blocks fetched side by side
from nirscan import scan
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
def jobs(year):
    from shapely.geometry import shape, box
    from shapely.ops import transform
    from pyproj import Transformer
    from icemask import POLY, hits
    T=Transformer.from_crs(4326,2056,always_xy=True); C={}
    for k in sorted(K.values(),key=lambda k:k["id"]):
        if not (k["id"].startswith("kry-"+year) and k["nrgb"] and k["geometry"]): continue
        g=transform(T.transform,shape(k["geometry"])).buffer(0)
        for i in hits(g):
            p=POLY[i].intersection(g)
            if p.is_empty: continue
            x0,y0,x1,y1=p.bounds
            for e in np.arange(np.floor(x0/200)*200,x1,200):
                for n in np.arange(np.floor(y0/200)*200,y1,200):
                    if p.intersects(box(e,n,e+200,n+200)):
                        L=C.setdefault((int(e),int(n)),[])
                        if k["id"] not in L: L.append(k["id"])
    return C
def work(a):
    (e,n),fl=a; best=(None,0.,pd.DataFrame())
    for fid in fl:
        try: T,km=scan(K[fid],e,n,e+200,n+200,lo=1.4,amin=.08)
        except Exception as x: return e,n,"ERR "+str(x)[:120],0.,pd.DataFrame()
        if km>best[1]: best=(fid,km,T)
        if km>.02: break
    fid,km,T=best
    if len(T): T=T[(T.nir_r>=1.45)&(T.share<=.08)]
    return e,n,fid or "none",km,T
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    year=sys.argv[1]; W=int(sys.argv[2]) if len(sys.argv)>2 else 6; limit=float(sys.argv[3])*60 if len(sys.argv)>3 else 1e9; t0=time.time(); out=f"{S}/search/out/nirsweep_{year}"
    C=jobs(year); done=set()
    if os.path.exists(out+".done"): done={tuple(map(int,l.split()[:2])) for l in open(out+".done") if l.strip()}
    J=sorted(((c,f) for c,f in C.items() if c not in done),key=lambda j:(j[1][0],j[0])); print(year,len(C),"cells on glacier ground,",len(done),"done before,",len(J),"to do; workers",W,flush=True); km=0.; n=0; spots=0; err=0
    with ProcessPoolExecutor(W) as p, open(out+".done","a") as D:
        for i in range(0,len(J),W*6):
            if time.time()-t0>limit: print("stopped at the time limit;",len(J)-i,"cells left",flush=True); break
            for z in as_completed([p.submit(work,j) for j in J[i:i+W*6]]):
                e,nn,fid,k,T=z.result(); n+=1; km+=k
                if fid.startswith("ERR"): err+=1; print(e,nn,fid,flush=True); continue          # not marked as done: tried again next time
                if len(T): T.to_csv(out+".csv",mode="a",header=not os.path.exists(out+".csv"),index=False); spots+=len(T)
                D.write(f"{e} {nn} {fid} {k:.4f}\n"); D.flush()
            if (i//(W*6))%10==0: print(time.strftime("%H:%M:%S"),n,"of",len(J),"cells,",round(km,1),"km2 with a picture,",spots,"spots,",err,"errors,",round(time.time()-t0),"s",flush=True)
        else: print("done",flush=True)
    print("finished run:",n,"cells,",round(km,1),"km2,",spots,"spots,",err,"errors,",round(time.time()-t0),"s",flush=True)
