import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]
import numpy as np, pandas as pd
from kyears import load
from kscan import gallery
def crimson(t): h=t.h; return t[h.between(-45,25)&(t.chroma>8)&(t.contrast>10)&(t.L>15)].sort_values("contrast",ascending=False)
if __name__=="__main__":
    name=sys.argv[1]; years=sys.argv[2].split(",") if len(sys.argv)>2 and sys.argv[2]!="all" else None; n=int(sys.argv[3]) if len(sys.argv)>3 else 14
    for r in load(name,years):
        t=r["t"]; 
        if not len(t): print("=====",r["flight"]["id"],r["kind"],f"{r['km2']:.3f} km2, no spots"); continue
        u=crimson(t); print("=====",r["flight"]["id"],r["kind"],f"{r['km2']:.3f} km2,",len(t),"spots kept; crimson:",len(u)); print(u[["E","N","length_m","width_m","azimuth","h","chroma","L","contrast","rate_km2"]].head(n).round(1).to_string(index=False))
