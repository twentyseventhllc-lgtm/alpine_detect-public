"""kc_list.py AREA YEARS [n] [out.jpg]: cloth-like red spots of an area on the glacier flights, best first"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, pandas as pd
from karea import table
from kry import items
from kscan import gallery
def crimson(t, lo=-45, hi=25, chroma=8, contrast=9, L=15): return t[t.h.between(lo,hi)&(t.chroma>chroma)&(t.contrast>contrast)&(t.L>L)].sort_values("contrast",ascending=False)
if __name__=="__main__":
    area,years=sys.argv[1],sys.argv[2].split(","); n=int(sys.argv[3]) if len(sys.argv)>3 else 30; out=sys.argv[4] if len(sys.argv)>4 else None
    for y in years:
        t,km=table(area,y); print("=====",area,y,{k:round(float(v),2) for k,v in km.items()},len(t),"spots kept")
        if not len(t): continue
        u=crimson(t); u=u[(u.rate_km2<200)|(u.contrast>18)].reset_index(drop=True); u["k"]=u.index; print(len(u),"cloth-like"); print(u[["k","E","N","length_m","width_m","azimuth","h","chroma","L","contrast","rate_km2","flight"]].head(n).round(1).to_string(index=False)); u.to_pickle(f"{S}/search/out/kcl_{area}_{y}.pkl")
        if out:
            for fid in u.head(n).flight.unique():
                f=[f for f in items(u.E.min()-5,u.N.min()-5,u.E.max()+5,u.N.max()+5) if f["id"]==fid]
                if f: gallery(f[0],u.head(n)[u.head(n).flight==fid],out.replace(".jpg",f"_{fid}.jpg"),n=48,kind=u[u.flight==fid].kind.iloc[0])
