"""onice.py: sondes that came down on (1973) glacier ground, with the flights that photographed the place afterwards"""
import sys,json,math,glob; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/search/sonde"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd; from near import table,ground; from icemask import POLY,NAMES,hits; from shapely.geometry import Point,shape; from shapely.ops import transform; from shapely.strtree import STRtree; from pyproj import Transformer
T=Transformer.from_crs(4326,2056,always_xy=True); K=[k for k in json.load(open(S+"/search/kry_all.json")) if k["id"]>="kry-2021" and k["geometry"] and (k["rgb"] or k["nrgb"])]; G=[transform(T.transform,shape(k["geometry"])).buffer(0) for k in K]; TR=STRtree(G)
R=table(sorted(glob.glob(S+"/search/sonde/site_*.json"))); O=[]
for r in R:
    if not r["fell"] or r["alt"]>6500: continue
    e,n,t=ground(r,2700.); 
    if not(2480000<e<2840000 and 1070000<n<1300000): continue
    p=Point(e,n); i=hits(p.buffer(300)); 
    if not i: continue
    f=[K[j]["id"] for j in TR.query(p,predicate="intersects") if K[j]["id"][4:14]>r["last"][:10]]; f=sorted(f)[:6]
    O.append(dict(serial=r["serial"],site=r["site"],landed=r["last"][:10],alt=r["alt"],E=r["E"],N=r["N"],gE=round(e),gN=round(n),drift=round(math.hypot(e-r["E"],n-r["N"])),vh=r["vh"],vv=r["vv"],ozone=r["xd"],glacier=NAMES[i[0]],later=" ".join(x[4:18] for x in f)))
O=pd.DataFrame(O).sort_values("landed"); O.to_csv(S+"/search/sonde/onice.csv",index=False); print(len(R),"sondes;",len(O),"came down within 300 m of glacier ground of 1973 (Payerne and Novara, Aug 2021 to Sep 2025);",(O.later!="").sum(),"of them on places photographed later"); print(O[(O.later!="")].sort_values("drift").head(40).to_string())
