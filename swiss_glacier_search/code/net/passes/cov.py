"""cov.py E N [Y0 Y1]: which flights claim to cover a place, and is there really a picture (reads 20 x 20 m)"""
import sys,json; S="/data/glacier_work"; sys.path[:0]=[S+"/search/."]; import fastread,numpy as np
from pyproj import Transformer; from shapely.geometry import shape,Point
E,N=float(sys.argv[1]),float(sys.argv[2]); y0,y1=(sys.argv[3:5]+["2017","2026"])[:2]; T=Transformer.from_crs(2056,4326,always_xy=True); p=Point(*T.transform(E,N))
for k in json.load(open(S+"/search/kry_all.json")):
    if not y0<=k["id"][4:8]<=y1: continue
    if shape(k["geometry"]).buffer(.0006).contains(p):
        for kind in ("rgb","nrgb"):
            if not k.get(kind): continue
            try: d=fastread.read(k[kind],E-10,N-10,E+10,N+10,conns=2); print(k["id"],kind,"valid %.2f"%np.asarray(d["valid"]).mean(),"mean",np.asarray(d["img"]).reshape(-1,np.asarray(d["img"]).shape[-1]).mean(0).round(0))
            except Exception as e: print(k["id"],kind,repr(e)[:80])
