"""ice motion around the red thing with yellow bits, Finsteraar arm, 18 Sept 2025: 2025 -> 2024 -> 2023 -> 2022 -> 2021 (backwards)"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, pandas as pd
from kry import items
from motion import mosaic, track
E,N=2654826.5,1155271.9; H=300.
F={f["id"]:f for f in items(E-300,N-300,E+300,N+300)}
for k in sorted(F): print(k, "rgb" if F[k]["rgb"] else "", "nrgb" if F[k]["nrgb"] else "", end=" | ")
print()
pick=lambda s:[f for k,f in F.items() if k.startswith(s)][0]
a={"2025-09-18":"kry-2025-09-18t1102","2024-08-22":"kry-2024-08-22t0842","2023-08-22":"kry-2023-08-22t0911","2022-08-23":"kry-2022-08-23t1057","2021-08-20":"kry-2021-08-20t1039"}
G={k:mosaic(pick(v),E-H,N-H,E+H,N+H,res=.25,step=150.) for k,v in a.items()}; print({k:round(float(v[1].mean()),2) for k,v in G.items()})
P=[(E+i,N+j) for i in range(-120,121,40) for j in range(-120,121,40)]
ks=list(a)
for u,v in zip(ks[:-1],ks[1:]):
    for patch in (40,60):
        t=track(G[u][0],G[v][0],E-H,N+H,P,patch=patch,reach=80,va=G[u][1],vb=G[v][1])
        if not len(t): print(u,v,"none"); continue
        g=t[(t.match>.3)&(t.gap>.06)]; print("==",u,"->",v,"patch",patch,len(t),"patches, clear",len(g),g[["dE","dN"]].median().round(2).to_dict() if len(g) else "", "spread",g[["dE","dN"]].std().round(2).to_dict() if len(g)>1 else "", "match",round(float(g.match.median()),2) if len(g) else ""); print(g.sort_values("gap",ascending=False).round(2).head(10).to_string(index=False))
