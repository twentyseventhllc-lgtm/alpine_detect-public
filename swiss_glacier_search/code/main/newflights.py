"""newflights.py: asks the open catalogue of swisstopo for glacier flights / countrywide photos that are not in our lists yet (read only)"""
import json,urllib.request,ssl,sys,re; S="/data/glacier_work/search/"
ctx=ssl.create_default_context(cafile="/root/.ccr/ca-bundle.crt"); B="https://data.geo.admin.ch/api/stac/v1/collections/"
def get(u): return json.load(urllib.request.urlopen(urllib.request.Request(u,headers={"User-Agent":"python-stac-check"}),timeout=60,context=ctx))
have={k["id"] for k in json.load(open(S+"kry_all.json"))}; print("known flights",len(have))
u=B+"ch.swisstopo.spezialbefliegungen/items?limit=100&datetime=2025-10-01T00:00:00Z/2026-12-31T00:00:00Z"; I=[]
while u and len(I)<3000:
    d=get(u); I+=d["features"]; u=next((l["href"] for l in d["links"] if l["rel"]=="next"),None)
print("items since Oct 2025:",len(I)); new=[i for i in I if i["id"] not in have]; print("not in our list:",len(new)); 
for i in sorted(I,key=lambda i:i["id"])[-400:]:
    if i["id"].startswith("kry") or i["id"] not in have: print(i["id"],i["properties"].get("datetime"),i["properties"].get("created","")[:10],"NEW" if i["id"] not in have else "")
c=get(B+"ch.swisstopo.spezialbefliegungen"); print("collection updated",c.get("updated"),c.get("extent",{}).get("temporal"))
c=get(B+"ch.swisstopo.swissimage-dop10"); print("countrywide photos updated",c.get("updated"),c.get("extent",{}).get("temporal"))
