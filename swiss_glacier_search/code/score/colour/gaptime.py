import sys,time; sys.argv=["x"]; import gapfill as G, pandas as pd, numpy as np
from shapely.geometry import shape, box
from shapely.ops import transform
from pyproj import Transformer
T=Transformer.from_crs(4326,2056,always_xy=True); J=G.S3.jobs("2025","both","nrgb"); d=pd.read_csv("out/ns3_2025_colour.done",sep=" ",header=None,names=["e","n","f","km"]).drop_duplicates(["e","n"],keep="last"); d=d[(d.km>0)&(d.km<.0396)]; r=d.sample(4,random_state=5)
for x in r.itertuples():
    e,n=int(x.e),int(x.n); print(e,n,x.f,x.km,len(J[(e,n)]),"files")
    for fid,kind in J[(e,n)]:
        t=time.time(); k=G.fastread.read(G.S3.K[fid][kind],e-6.,n-6.,e+206.,n+206.,conns=3); t1=time.time(); g=G.grid(k,e,n); P=transform(T.transform,shape(G.S3.K[fid]["geometry"])).buffer(0); b=box(e,n,e+200,n+200); print("   ",fid,kind,"read %.1f s"%(t1-t),"picture %.2f"%g.mean(),"outline %.2f"%(P.intersection(b).area/4e4))
