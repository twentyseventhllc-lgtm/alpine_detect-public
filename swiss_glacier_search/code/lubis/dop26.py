import json,urllib.request,pandas as pd,time,concurrent.futures as cf
def post(u,body):
    r=urllib.request.Request(u,data=json.dumps(body).encode(),headers={"content-type":"application/json"}); return json.load(urllib.request.urlopen(r,timeout=60))
def box(b):
    out=[]; u="https://data.geo.admin.ch/api/stac/v1/search"; body={"collections":["ch.swisstopo.swissimage-dop10"],"bbox":b,"datetime":"2026-01-01T00:00:00Z/2026-12-31T23:59:59Z","limit":100}
    for _ in range(80):
        d=post(u,body); out+=[(f["id"],[a["href"] for a in f["assets"].values()],f["properties"].get("datetime"),f["properties"].get("created","")[:10]) for f in d["features"]]; n=[l for l in d["links"] if l["rel"]=="next"]
        if not n: break
        u=n[0]["href"]; body=n[0].get("body",body) if n[0].get("body") else body
        if n[0].get("merge") and n[0].get("body"): body={**{"collections":["ch.swisstopo.swissimage-dop10"],"bbox":b,"datetime":"2026-01-01T00:00:00Z/2026-12-31T23:59:59Z","limit":100},**n[0]["body"]}
    return out
B=[[x,y,x+.5,y+.25] for x in [6.5+.5*i for i in range(8)] for y in [45.8+.25*j for j in range(5)]]; t0=time.time(); R={}
with cf.ThreadPoolExecutor(8) as ex:
    for b,o in zip(B,ex.map(box,B)):
        for r in o: R[r[0]]=r
print(len(R),"tiles of 2026 in the Alps box",round(time.time()-t0),"s"); T=[]
for i,h,dt,cr in R.values(): e,n=i.split("_")[-1].split("-"); T.append((int(e),int(n),dt,cr,[x for x in h if "_0.1_" in x][:1] or h[:1]))
T=pd.DataFrame(T,columns=["tE","tN","dt","created","href"]); T.to_csv("dop26.csv",index=False); print(T.head(2).to_string()); print(T.created.value_counts().head(10).to_dict())
A=pd.read_csv("../net/passes/never.csv"); m=A.merge(T[["tE","tN"]],on=["tE","tN"]); print("never-flown squares on new 2026 tiles:",len(m),round(m.km2.sum(),1),"km2, ice",round(m.ice.sum(),1))
import glob
g=[]
for f in glob.glob("../net/passes/all.csv"):
    a=pd.read_csv(f); a["tE"]=(a.E//1000).astype(int); a["tN"]=(a.N//1000).astype(int); a=a.drop_duplicates(["E","N"]); mm=a.merge(T[["tE","tN"]],on=["tE","tN"]); print("flown squares on new 2026 tiles:",len(mm),"of",len(a),round(mm.ice.sum(),1))
