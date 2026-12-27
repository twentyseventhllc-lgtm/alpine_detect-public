"""ice motion around the red object at the Lauteraar arm: 2022 -> 2023 -> 2024 -> 2025"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, pandas as pd, pickle
from kry import items
from motion import mosaic, track

E,N=2656000.1,1159405.1; H=260.
F={f["id"]:f for f in items(E-300,N-300,E+300,N+300)}
pick=lambda s:[f for k,f in F.items() if k.startswith(s)][0]
a={"2022-08-24":"kry-2022-08-24t0956","2023-08-20":"kry-2023-08-20t0847","2024-08-22":"kry-2024-08-22t0856","2025-09-18":"kry-2025-09-18t1022"}
G={k:mosaic(pick(v),E-H,N-H,E+H,N+H,res=.25,step=130.) for k,v in a.items()}; print({k:round(float(v[1].mean()),2) for k,v in G.items()})
P=[(E+i,N+j) for i in range(-90,91,30) for j in range(-90,91,30)]
ks=list(a)
for u,v in zip(ks[:-1],ks[1:]):
    for patch in (40,60):
        t=track(G[u][0],G[v][0],E-H,N+H,P,patch=patch,reach=80,va=G[u][1],vb=G[v][1])
        if not len(t): print(u,v,"none"); continue
        g=t[(t.match>.3)&(t.gap>.06)]; print("==",u,"->",v,"patch",patch,len(t),"patches, clear",len(g),g[["dE","dN"]].median().round(2).to_dict() if len(g) else "", "spread",g[["dE","dN"]].std().round(2).to_dict() if len(g)>1 else "", "match",round(float(g.match.median()),2) if len(g) else ""); print(g.sort_values("gap",ascending=False).round(2).head(8).to_string(index=False))
