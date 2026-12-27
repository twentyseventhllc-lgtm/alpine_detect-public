import sys,json,math; sys.dont_write_bytecode=True; sys.path.insert(0,"."); import numpy as np, glob
from pyproj import Transformer
T=Transformer.from_crs(4326,2056,always_xy=True)
def table(files):
    R={}
    for f in files:
        for k,z in json.load(open(f)):
            z=[q for q in z if q.get("lat") is not None]; a,h,l=z[0],max(z,key=lambda q:q["alt"]),z[-1]; s=a["serial"]; E,N=T.transform(l["lon"],l["lat"])
            r=dict(serial=s,site=a.get("launch_site") or k.split("/")[1],start=a["datetime"][:16],type=l.get("subtype") or l["type"],top=round(h["alt"]),last=l["datetime"][:19],alt=round(l["alt"]),E=round(E),N=round(N),vh=l.get("vel_h"),vv=l.get("vel_v"),hd=l.get("heading"),xd=bool(any(q.get("xdata") for q in z)),fell=h["alt"]>l["alt"]+300)
            if s not in R or r["last"]>R[s]["last"]: R[s]=r
    return list(R.values())
def ground(r,g=2450.):
    """rough place where the sonde reached the ground height g when the last speeds went on (longer if it was still high)"""
    if r["vh"] is None or not r["vv"] or r["vv"]>-.5 or r["hd"] is None or not r["fell"]: return r["E"],r["N"],None
    t=max(0,(r["alt"]-g))/(-r["vv"]*math.exp(-(r["alt"]-g)/2/16600) if r["alt"]>g else 1); return r["E"]+t*r["vh"]*math.sin(math.radians(r["hd"])),r["N"]+t*r["vh"]*math.cos(math.radians(r["hd"])),t
if __name__=="__main__":
    R=table(sys.argv[3:]); e0,n0=float(sys.argv[1]),float(sys.argv[2]); print(len(R),"different sondes; came down (last position after the burst):",sum(r["fell"] for r in R),"; types",{t:sum(r["type"]==t for r in R) for t in set(r["type"] for r in R)})
    for r in R: r["gE"],r["gN"],r["t"]=ground(r); r["d_last"]=math.hypot(r["E"]-e0,r["N"]-n0)/1000; r["d_gr"]=math.hypot(r["gE"]-e0,r["gN"]-n0)/1000
    for r in sorted(R,key=lambda r:min(r["d_last"],r["d_gr"]))[:28]: print(r["serial"],r["type"],"start",r["start"],"top",r["top"],"last",r["last"],"at",r["alt"],"m",f"{r['E']}/{r['N']}",f"d {r['d_last']:.1f} km","speed",r["vh"] and round(r["vh"],1),"down",r["vv"] and round(r["vv"],1),"towards",r["hd"] and round(r["hd"]),"-> ground",f"{r['gE']:.0f}/{r['gN']:.0f}",f"d {r['d_gr']:.1f} km",("after %.0f s"%r["t"]) if r["t"] is not None else "","XDATA(ozone)" if r["xd"] else "","" if r["fell"] else "NOT YET FALLING")
