import sys,json,math,glob; sys.path.insert(0,"."); sys.dont_write_bytecode=True
from near import table,ground
import numpy as np
F=sorted(glob.glob("site_06610_*.json")); raw={}
for f in F:
    for k,z in json.load(open(f)):
        for q in z:
            s=q.get("serial"); 
            if s: raw.setdefault(s,[]).append(q)
oz={s for s,z in raw.items() if any((q.get("xdata") or "") for q in z)}
R=table(F); 
for r in R: r["gE"],r["gN"],r["t"]=ground(r); r["oz"]=r["serial"] in oz
print("Payerne sondes",len(R),"with ozone data",sum(r["oz"] for r in R),"span",min(r["start"] for r in R),max(r["start"] for r in R)); print("ozone launches by weekday (Mon=0):",np.bincount([__import__("datetime").date.fromisoformat(r["start"][:10]).weekday() for r in R if r["oz"]],minlength=7).tolist())
P={"Unteraar red thing":(2656000.,1159405.,"2023-08-20","2024-08-22"),"Rhone red thing":(2672880.,1159541.,"2021-08-20","2022-07-16"),"Breithorn band":(2625010.,1089860.,"2021-08-14","2025-09-06")}
for n,(e,m,a,b) in P.items():
    print("=====",n,a,"to",b)
    for lab,sel in (("OZONE only",[r for r in R if r["oz"]]),("all",R)):
        L=sorted([(round(min(math.hypot(r["E"]-e,r["N"]-m),math.hypot(r["gE"]-e,r["gN"]-m))/1000,2),r) for r in sel if a<=r["start"][:10]<=b],key=lambda q:q[0]); print(lab,len(L),"sondes in the window"); 
        for d,r in L[:6]: print(f"   {d} km  {r['serial']} {r['start']} ozone={r['oz']} last {r['E']}/{r['N']} at {r['alt']} m, sinking {r['vv'] and round(r['vv'],1)}, computed ground {r['gE']:.0f}/{r['gN']:.0f}")
e,m=2625010.,1089860.; Y=4.1
for rad in (5,10,15,20,30):
    A=math.pi*rad**2; al=sum(math.hypot(r["gE"]-e,r["gN"]-m)<rad*1000 for r in R if r["fell"]); o=sum(math.hypot(r["gE"]-e,r["gN"]-m)<rad*1000 for r in R if r["fell"] and r["oz"]); print(f"Breithorn, {rad} km around: all {al} = {al/A/Y:.4f} per km2 and year; ozone {o} = {o/A/Y:.5f}")
