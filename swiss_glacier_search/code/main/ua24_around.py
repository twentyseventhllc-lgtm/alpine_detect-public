import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, pandas as pd, cv2
from karea import table
from kry import items, read, tile
from kscan import scan_box
for y,(e,n) in {"2022":(2655966.,1159434.),"2021":(2655949.,1159448.)}.items():
    t,km=table("unteraar",y); num=["E","N","length_m","width_m","h","chroma","L","contrast"]; t[num]=t[num].astype(float); r=np.hypot(t.E.values-e,t.N.values-n); m=(r<250)&(t.h.values>-45)&(t.h.values<40)&(t.chroma.values>6); u=t.loc[m,num+["flight"]].copy(); u["r"]=r[m]; print(y,"reddish spots within 250 m of the place expected:",len(u)); print(u.sort_values("contrast",ascending=False).head(5).round(1).to_string(index=False))
E,N=2656000.1,1159405.1; f=[f for f in items(E-200,N-200,E+200,N+200) if f["id"].startswith("kry-2024-08-22t0856")][0]; W=600; T=[]
for cols in (("red",),("yellow",),("blue",),("orange",),("green",)):
    try: t,km2=scan_box(f,E-W,N-W,E+W,N+W,cols,half=True,step=300.)
    except Exception as x: print(cols,"not known:",str(x)[:80]); continue
    if len(t): t["r"]=np.hypot(t.E.astype(float)-E,t.N.astype(float)-N); t["col"]=cols[0]; t=t[t.contrast.astype(float)>9]; T.append(t.head(25)); print(cols,round(km2,2),"km2",len(t),"spots"); print(t[["E","N","r","length_m","width_m","h","chroma","L","contrast"]].head(12).astype(float).round(1).to_string(index=False))
t=pd.concat(T); P=[]
for r in t.sort_values("contrast",ascending=False).head(40).itertuples():
    d=read(f["rgb"],r.E-3.6,r.N-3.6,r.E+3.6,r.N+3.6); d["img"]=d["img"][...,:3]; P.append(tile(d,r.E,r.N,6,300,f"{r.col} {r.E:.0f}/{r.N:.0f} {r.r:.0f} m"))
while len(P)%8: P.append(np.full((300,300,3),255,np.uint8))
cv2.imwrite(S+"/search/look/ua24_around.jpg",np.vstack([np.hstack(P[i:i+8]) for i in range(0,len(P),8)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
