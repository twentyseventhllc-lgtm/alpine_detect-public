"""icemask.py: outlines of all Swiss glaciers in 1973 (larger than today, so the ground freed since then is included), from the public copy of the project (GLAMOS)"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import shapefile, numpy as np
from shapely.geometry import shape, box
from shapely.strtree import STRtree
G="/data/alpine_detect/data/glamos/sgi1973/SGI_1973"
_r=shapefile.Reader(G,encoding="utf-8",encodingErrors="replace"); _f=[f[0] for f in _r.fields[1:]]; NAMES=[]; POLY=[]
for s in _r.iterShapeRecords():
    g=shape(s.shape.__geo_interface__).buffer(0)
    if not g.is_empty: POLY.append(g); NAMES.append(dict(zip(_f,s.record)).get("SGI"))
TREE=STRtree(POLY)
def hits(g): return [int(i) for i in TREE.query(g,predicate="intersects")]
def name(E,N,tol=30.):
    from shapely.geometry import Point
    i=TREE.query(Point(E,N).buffer(tol),predicate="intersects"); return NAMES[int(i[0])] if len(i) else ""
if __name__=="__main__":
    import json
    from shapely.ops import transform, unary_union
    from pyproj import Transformer
    T=Transformer.from_crs(4326,2056,always_xy=True); K=json.load(open(S+"/search/kry_all.json")); print(len(POLY),"glaciers",round(sum(p.area for p in POLY)/1e6),"km2")
    for y in ("2024","2025","2026"):
        tot=0; U=[]; n=0
        for k in K:
            if not k["id"].startswith("kry-"+y) or not k["nrgb"]: continue
            g=transform(T.transform,shape(k["geometry"])).buffer(0); a=[POLY[i].intersection(g) for i in hits(g)]; q=sum(p.area for p in a)/1e6; tot+=q; n+=1; U.append(g)
        U=unary_union(U); one=sum(POLY[i].intersection(U).area for i in hits(U))/1e6; print(y,n,"flights; glacier area inside, counted per strip",round(tot),"km2; each spot once",round(one),"km2; glaciers touched",len(hits(U)))
