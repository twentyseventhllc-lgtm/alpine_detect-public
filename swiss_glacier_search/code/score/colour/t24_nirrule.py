"""t24_nirrule.py: what does the infrared rule for plants and shade cost? Painted cloth has no infrared value of its own, so one is ASSUMED here (relative to the surroundings; the known real pieces have 1.5 to 1.9)"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]
import pandas as pd,numpy as np,os; import colscan as c; O=S+"/search/score/colour/out/"; P=pd.read_csv(O+"painted.csv"); n=P.groupby("col").size(); F=P[P.s.notna()]; out={}
for nir in (None,.5,.9,1.3,1.6,1.9): r=F.assign(NIR=np.nan if nir is None else nir); out["no value" if nir is None else nir]=(r[c.keep(r)].groupby("col").size()/n).round(2)
D=pd.DataFrame(out).fillna(0); print("share of painted pieces found, by assumed infrared brightness"); print(D.to_string()); print("all",{k:round(float((D[k]*n).sum()/n.sum()),3) for k in D})
for t in ("f26","g26","sp26"):
    km=sum(float(l.split()[3]) for l in open(O+t+"_colour.done")); T=pd.concat([pd.read_csv(O+t+x) for x in ("_colour.csv","_colour_weak.csv") if os.path.exists(O+t+x)]); a=c.keep(T,c.WEAK); b=c.keep(T.assign(NIR=np.nan),c.WEAK); g=c.keep(T); print(t,"per km2: things %.0f, weak now %.0f, weak without the infrared rule %.0f"%(g.sum()/km,(a&~g).sum()/km,(b&~g).sum()/km))
