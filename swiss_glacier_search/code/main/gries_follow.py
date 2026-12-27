import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2, pandas as pd
from kry import items, read, tile
from specks import specks
from motion import grid, track
E,N=2667163.7,1142547.3; H=70; F=[f for f in items(E-10,N-10,E+10,N+10) if f["id"].startswith("kry") and f["rgb"] and f["day"]>="2015"]; G={}
for f in F:
    d=read(f["rgb"],E-H,N-H,E+H,N+H)
    if d["valid"].mean()<.5: print(f["id"],"not covered"); continue
    t,sd=specks(d["img"],d["res"],d["E0"],d["N1"],thr=6,amin=6.5); t=t[(t.b>-.8*t.a)]; t["d"]=np.hypot(t.E-E,t.N-N); print("==",f["id"],"pixel",d["res"],"noise %.2f"%sd,len(t)); print(t[t.px>=2].head(7).round(2).to_string(index=False)); G[f["id"]]=grid(f,E-H,N-H,E+H,N+H,.25)
ids=list(G); P=[(E+i,N+j) for i in (-20,-10,0,10,20) for j in (-20,-10,0,10,20)]
def mv(a,b,reach):
    t=track(G[a][0],G[b][0],E-H,N+H,P,patch=36,reach=reach,s=3.); g=t[(t.match>.3)&(t.gap>.08)]; print(a[4:14],"->",b[4:14],"clear",len(g),"of",len(t),g[["dE","dN","match"]].median().round(2).to_dict() if len(g) else t[["match","gap"]].median().round(2).to_dict())
for a,b,r in (("kry-2022-07-13t10530000","kry-2022-09-12t10280000",8),("kry-2022-07-13t10530000","kry-2023-08-20t08340000",20),("kry-2022-09-12t10280000","kry-2023-08-20t08340000",20)):
    if a in G and b in G: mv(a,b,r)
for i in ids:
    if i[4:8] in ("2018","2020") : mv(i,"kry-2022-07-13t10530000",25)
