"""upslope.py: small red specks on the whole tongue and icefall above and below the pieces, flight by flight, with a gallery"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, pandas as pd, cv2
from concurrent.futures import ThreadPoolExecutor
from kry import items, read, tile
from specks import specks
def run(fid,box,step=100.,b=-.75):
    f=[f for f in items(*box) if f["id"]==fid][0]; C=[(e,n) for e in np.arange(box[0],box[2],step) for n in np.arange(box[1],box[3],step)]
    def one(c):
        e,n=c; d=read(f["rgb"],e-3,n-3,e+step+3,n+step+3)
        if d["valid"].mean()<.05: return None,0
        t,sd=specks(d["img"],d["res"],d["E0"],d["N1"],thr=6,amin=9); t=t[(t.E>=e)&(t.E<e+step)&(t.N>=n)&(t.N<n+step)&(t.b>b*t.a)&(t.px>=3)&(t.L>28)]; t["sd"]=sd; return t,d["valid"].mean()*step*step/1e6
    with ThreadPoolExecutor(4) as p: R=list(p.map(one,C))
    T=[r[0] for r in R if r[0] is not None]; return f,(pd.concat(T,ignore_index=True).sort_values("a",ascending=False).reset_index(drop=True) if T else pd.DataFrame()),sum(r[1] for r in R)
if __name__=="__main__":
    box=(2624600,1089300,2625300,1090300)
    for fid in ("kry-2023-08-21t09070000","kry-2024-08-20t10560000","kry-2025-09-06t10400000","kry-2021-08-14t10490000","kry-2018-09-11t11280000","kry-2022-07-15t09200000","kry-2019-09-03t12490000"):
        f,t,km=run(fid,box); print("==",fid,f"{km:.2f} km2",len(t)); print(t.head(24).round(2).to_string(index=False)); t.to_pickle(f"{S}/search/out/up_{fid}.pkl"); P=[]
        for r in t.head(24).itertuples(): d=read(f["rgb"],r.E-2.8,r.N-2.8,r.E+2.8,r.N+2.8); P.append(tile(d,r.E,r.N,5,250,f"{f['day'][:4]} E{r.E:.0f} N{r.N:.0f}"))
        while len(P)%8: P.append(np.full((250,250,3),255,np.uint8))
        if P: cv2.imwrite(f"{S}/search/look/up_{fid[4:8]}.jpg",np.vstack([np.hstack(P[i:i+8]) for i in range(0,len(P),8)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
