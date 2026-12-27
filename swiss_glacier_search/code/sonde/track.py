import sys,json,gzip,os,math; sys.dont_write_bytecode=True; sys.path.insert(0,"."); import numpy as np
from sh import get,B
from pyproj import Transformer
T=Transformer.from_crs(4326,2056,always_xy=True)
def track(s):
    f=f"track_{s}.json.gz"
    if not os.path.exists(f): open(f,"wb").write(get(B+f"serial/{s}.json.gz"))
    b=open(f,"rb").read(); b=gzip.decompress(b) if b[:2]==b"\x1f\x8b" else b; return json.loads(b)
if __name__=="__main__":
    s=sys.argv[1]; F=track(s); print(len(F),"frames; keys of the last:",sorted(F[-1].keys())); d={}
    for q in F:
        if q.get("lat") is None: continue
        d.setdefault(q["datetime"][:19],q)
    K=sorted(d); print("first",K[0],"last",K[-1],"seconds with data",len(K)); top=max(K,key=lambda k:d[k]["alt"]); print("burst",top,round(d[top]["alt"]),"m"); print("receivers in the last 3 minutes of data:",sorted({q["uploader_callsign"] for q in F if q["datetime"][:19]>=K[-min(180,len(K))]}))
    P=[(k,d[k]) for k in K if k>top]; step=max(1,len(P)//45)
    for k,q in P[::step][-30:]+P[-12:]: E,N=T.transform(q["lon"],q["lat"]); print(k,f"{q['alt']:.0f} m {E:.0f}/{N:.0f} speed {q.get('vel_h',0):.1f} down {q.get('vel_v',0):.1f} towards {q.get('heading',0):.0f} sats {q.get('sats')} to the red thing {math.hypot(E-2656000,N-1159405):.0f} m, bearing to it {math.degrees(math.atan2(2656000-E,1159405-N))%360:.0f}")
