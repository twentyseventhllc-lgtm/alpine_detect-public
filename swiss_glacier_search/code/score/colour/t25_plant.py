import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]
import pandas as pd,numpy as np,os; import colscan as c; O=S+"/search/score/colour/out/"; P=pd.read_csv(O+"painted.csv"); n=P.groupby("col").size(); F=P[P.s.notna()]
Q=[]; KM=0
for t in ("f26","g26","sp26"): KM+=sum(float(l.split()[3]) for l in open(O+t+"_colour.done")); Q+=[pd.read_csv(O+t+x) for x in ("_colour.csv","_colour_weak.csv") if os.path.exists(O+t+x)]
Q=pd.concat(Q)
for name,pl in (("no infrared rule",(99,0)),("p11: 1.35, any red",(1.35,99)),("1.35, red<1.2",(1.35,1.2)),("1.35, red<1.0",(1.35,1.)),("1.35, red<0.9",(1.35,.9)),("1.6, red<1.0",(1.6,1.)),("1.6, red<1.2",(1.6,1.2))):
    c.PLANT=pl; g=Q[c.keep(Q)]; r={}
    for nir in (1.3,1.6,1.9): f=F.assign(NIR=nir); r[nir]=(f[c.keep(f)].groupby("col").size()/n).fillna(0)
    print("%-20s things per km2 2026: %.1f (yellow %d green %d) | found at infrared 1.3/1.6/1.9:"%(name,len(g)/KM,(g.cls=="yellow").sum(),(g.cls=="green").sum())," ".join(f"{k} "+"/".join("%.2f"%r[x].get(k,0) for x in r) for k in ("yellow","yellow, faded","olive","green")),"| all","/".join("%.3f"%((r[x].reindex(n.index).fillna(0)*n).sum()/n.sum()) for x in r))
