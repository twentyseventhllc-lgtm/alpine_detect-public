"""sonde.py E N [DAY]: nearest known weather balloon landings (archive 31 Jul 2021 - 30 Sep 2025; ozone sondes have a red parachute, others white or orange; the sonde itself is a white box about 0.15-0.3 m)"""
import sys,glob; S="/data/glacier_work/search/sonde/"; sys.path.insert(0,S); import near,math; E,N=float(sys.argv[1]),float(sys.argv[2]); day=sys.argv[3] if len(sys.argv)>3 else "9999"; R=[r for r in near.table(sorted(glob.glob(S+"site_06610_*.json"))) if r["start"][:10]<=day]
for r in R: g=near.ground(r); r["d"]=min(math.hypot(r["E"]-E,r["N"]-N),math.hypot(g[0]-E,g[1]-N))/1000
print(len(R),"balloons started before",day)
for r in sorted(R,key=lambda r:r["d"])[:6]: print(f"{r['d']:.1f} km",r["start"],r["type"],"last height",r["alt"],"m","OZONE (red parachute)" if r["xd"] else "")
