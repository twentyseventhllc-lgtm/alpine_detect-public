import os; os.environ.update(OMP_NUM_THREADS="1")
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np,fastread; from nirsweep3 import K
P=[("Finsteraar thing",2654826.5,1155272.1,"kry-2025-09-18"),("sky-blue piece",2654881.6,1155026.8,"kry-2025-09-18"),("Gries pair",2667653.1,1143434.9,"kry-2025-09-06"),("Gries T",2669944.4,1144989.1,"kry-2025-09-06"),("Breithorn largest",2624977.0,1089825.3,"kry-2025-09-06"),("2656156 camp",2656156.7,1154501.5,"kry-2025-09-18"),("2659806 camp",2659806.4,1155846.9,"kry-2025-09-18")]
from shapely.geometry import shape,Point; from shapely.ops import transform; from pyproj import Transformer; T=Transformer.from_crs(4326,2056,always_xy=True)
G={k:transform(T.transform,shape(v["geometry"])).buffer(0) for k,v in K.items() if k.startswith("kry-2025") and v["geometry"]}
for name,e,n,day in P:
    print(name)
    for k in sorted(G):
        if G[k].distance(Point(e,n))>300: continue
        for kind in ("rgb","nrgb"):
            if not K[k].get(kind): print("  ",k,kind,"no such file"); continue
            try: d=fastread.read(K[k][kind],e-10,n-10,e+10,n+10,conns=2); v=d["valid"]; m=v.shape[0]//2; print("  ",k,kind,"picture here:",bool(v[m-3:m+4,m-3:m+4].all()),"share valid %.2f"%v.mean(),"res",d["res"],"distance to outline %.0f m"%G[k].exterior.distance(Point(e,n)) if G[k].geom_type=="Polygon" else "",flush=True)
            except Exception as x: print("  ",k,kind,type(x).__name__,str(x)[:100])
