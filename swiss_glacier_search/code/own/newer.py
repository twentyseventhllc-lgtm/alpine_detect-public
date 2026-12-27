import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/search/score/colour"]; sys.dont_write_bytecode=True
import json,urllib.request as u,urllib.parse as q; from pyproj import Transformer
T=Transformer.from_crs(2056,4326,always_xy=True)
def get(url):
    r=u.Request(url,headers={"User-Agent":"python-client"}); return json.load(u.urlopen(r,timeout=40))
base="https://data.geo.admin.ch/api/stac/v0.9/collections/"
for nm,E,N in (("Finsteraar",2654826.5,1155272.1),("Gries",2667653.1,1143434.9),("Breithorn",2625000,1089850)):
    a=T.transform(E-60,N-60); b=T.transform(E+60,N+60); box=",".join("%.6f"%v for v in (*a,*b))
    for c in ("ch.swisstopo.spezialbefliegungen","ch.swisstopo.swissimage-dop10"):
        ids=[]; url=base+c+"/items?"+q.urlencode({"bbox":box,"limit":100})
        while url:
            d=get(url); ids+=[f["id"] for f in d["features"]]; url=next((l["href"] for l in d.get("links",[]) if l.get("rel")=="next"),None)
        print(nm,c.split(".")[-1],len(ids),"newest:",sorted(ids)[-5:])
# all 2026 flights now listed anywhere
ids=[]; url=base+"ch.swisstopo.spezialbefliegungen/items?"+q.urlencode({"datetime":"2026-01-01T00:00:00Z/2027-01-01T00:00:00Z","limit":100}); n=0
while url and n<30: d=get(url); n+=1; ids+=[(f["id"],f["properties"].get("created","")[:10],f["properties"].get("updated","")[:10]) for f in d["features"]]; url=next((l["href"] for l in d.get("links",[]) if l.get("rel")=="next"),None)
print("2026 items:",len(ids)); [print("  ",*i) for i in sorted(ids)]
