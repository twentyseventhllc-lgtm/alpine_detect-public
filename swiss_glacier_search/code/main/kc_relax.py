"""kc_relax.py AREA YEAR OUT [n]: weaker reds too (a small or dull red jacket), best first by colour contrast against how often such spots occur on that flight; one gallery for all flights of the year"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from karea import table
from kry import items, read, tile
from kscan import rgb8
a,y,out=sys.argv[1:4]; n=int(sys.argv[4]) if len(sys.argv)>4 else 40
t,km=table(a,y); num=["E","N","length_m","width_m","h","chroma","L","contrast"]; t[num]=t[num].astype(float); u=t[t.h.between(-45,28)&(t.chroma>6)&(t.contrast>6)&(t.L>12)].copy(); print(len(t),"spots,",len(u),"reddish; per flight",u.flight.value_counts().to_dict())
# neighbours of the same kind within 60 m on the same flight: rust-coloured rock comes in crowds, a jacket alone
u["crowd"]=0
for f,g in u.groupby("flight"):
    X=g[["E","N"]].values.astype(float); u.loc[g.index,"crowd"]=[int((np.hypot(*(X-p).T)<60).sum())-1 for p in X]
u["score"]=u.contrast-2.*np.log2(1+u.crowd)-.15*np.maximum(0,u.h-12); u=u.sort_values("score",ascending=False).head(n).reset_index(drop=True)
print(u[["E","N","length_m","width_m","h","chroma","L","contrast","crowd","score","flight"]].round(1).to_string()); F={f["id"]:f for f in items(u.E.min()-5,u.N.min()-5,u.E.max()+5,u.N.max()+5)}; P=[]
for i,r in u.iterrows():
    f=F[r.flight]; d=read(f["rgb"],r.E-4.6,r.N-4.6,r.E+4.6,r.N+4.6); d["img"]=rgb8(f,d) if d["img"].dtype!=np.uint8 else d["img"][...,:3]; P.append(tile(d,r.E,r.N,8,300,f"{i} {f['day'][2:]} {f['time'][:5]} {r.E:.0f}/{r.N:.0f}"))
while len(P)%8: P.append(np.full((300,300,3),255,np.uint8))
cv2.imwrite(out,np.vstack([np.hstack(P[i:i+8]) for i in range(0,len(P),8)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
