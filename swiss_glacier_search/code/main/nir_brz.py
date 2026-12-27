"""infrared-bright pieces at the foot of the Breithorn icefall: every flight with an infrared band that shows the place"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import json, numpy as np, pandas as pd
from kry import read
from nirscan import scan
K=json.load(open(S+"/search/kry_all.json")); A=[]
for k in K:
    if not k["nrgb"] or not k["id"].startswith("kry-202") or k["day"][:4] not in ("2024","2025","2026"): continue
    try: d=read(k["nrgb"],2624990,1089840,2625010,1089860)
    except Exception as e: print(k["id"],"ERR",str(e)[:80]); continue
    c=float((d["img"].max(2)>0).mean())
    if c<.5: continue
    T,km=scan(k,2624850,1089700,2625150,1090000,lo=1.3); print(k["id"],"covers; spots over 1.3:",len(T),"in",round(km,3),"km2",flush=True); A.append(T)
t=pd.concat(A); t.to_csv(S+"/search/out/nir_brz.csv",index=False)
for fid,g in t.groupby("flight"):
    h=g[(g.nir_r>1.4)&(g.share<.06)&(g.NIR>.9)].sort_values("nir_r",ascending=False); h=h.assign(kind=np.where(h.R/h.G>1.2,"red","dull")); print("==",fid,len(h),"spots over 1.4"); print(h[["E","N","area","length","width","nir_r","top","share","NIR","R","G","B","kind"]].round(2).head(30).to_string(index=False))
