"""all glacier flights with an infrared band: id, day, area"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import json
from place import W
from shapely.geometry import shape; from shapely.ops import transform; from pyproj import Transformer
T=Transformer.from_crs(4326,2056,always_xy=True); API="https://data.geo.admin.ch/api/stac/v1/collections/ch.swisstopo.spezialbefliegungen/items"
url,p,F=API,{"limit":100},[]
while url:
    j=W.get(url,params=p,timeout=60).json(); p=None; F+=j["features"]; url=next((k["href"] for k in j.get("links",[]) if k.get("rel")=="next"),None)
out=[]
for f in F:
    A={k.split(f["id"]+"-")[-1]:v["href"] for k,v in f["assets"].items()}; n=next((v for k,v in A.items() if "nrgb" in k or "rgbn" in k),None); r=next((v for k,v in A.items() if k.endswith("rgb-mosaic.tif")),None); g=transform(T.transform,shape(f["geometry"])) if f.get("geometry") else None
    out.append(dict(id=f["id"],day=f["properties"]["datetime"][:10],time=f["properties"]["datetime"][11:16],rgb=r,nrgb=n,dsm=next((v for k,v in A.items() if "dsm-raster" in k),None),area=round(g.area/1e6,1) if g else None,geometry=f.get("geometry")))
json.dump(out,open(S+"/search/kry_all.json","w")); import collections
c=collections.defaultdict(lambda:[0,0,0,0.])
for o in out: y=o["id"][:3]+o["day"][:4]; c[y][0]+=1; c[y][1]+=o["rgb"] is not None; c[y][2]+=o["nrgb"] is not None; c[y][3]+=(o["area"] or 0) if o["nrgb"] else 0
for y in sorted(c): print(y,"flights",c[y][0],"rgb",c[y][1],"infrared",c[y][2],"km2 with infrared",round(c[y][3]))
