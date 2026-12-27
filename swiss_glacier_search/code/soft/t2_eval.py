import sys,glob; S="/data/glacier_work"; import numpy as np,pandas as pd
O=S+"/search/soft/"; T=pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(O+"t2_[01].pkl"))],ignore_index=True); ids=np.concatenate([np.loadtxt(f,int,ndmin=1) for f in sorted(glob.glob(O+"t2_[01].ids"))]); P=pd.read_csv(S+"/search/score/paint/painted.csv"); P=P[P.id.isin(ids)].copy(); P["w"]=1.; n0={l:P[(P.v==0)&(P.light==l)].id.nunique() for l in ("sun","shade")}; L=P[P.v==0].set_index("id").light; T["light"]=L.reindex(T.id).values; T["hit"]=T.hit.fillna(False).astype(bool)
def show(name,k):
    q=T[k&T.hit][["id","v"]].drop_duplicates(); q["f"]=1; g=P.merge(q,on=["id","v"],how="left"); g["f"]=g.f.fillna(0)
    for l in ("sun","shade"):
        a=g[g.light==l]; ord_=a[a.clothing.isin(["dark","blue","red","olive","wool"])]; u=T[k&(T.v==-1)&(T.light==l)]
        print(f"{name:26s} {l:5s} all {a.f.mean()*100:.0f}% of {len(a)} | "+" ".join(f"{z} {a[a.kind==z].f.mean()*100:.0f}" for z in ("whole","half","bundle","torn"))+" | ordinary clothing "+f"{ord_.f.mean()*100:.0f}: "+" ".join(f"{z} {ord_[ord_.kind==z].f.mean()*100:.0f}" for z in ("whole","half","bundle","torn"))+" | "+" ".join(f"{z} {a[a.clothing==z].f.mean()*100:.0f}" for z in sorted(a.clothing.unique()))+" | "+" ".join(f"{z} {a[a.surface==z].f.mean()*100:.0f}" for z in ("clean ice","dirty ice","debris","rock","snow"))+f" | false {len(u)/n0[l]/196e-6:.0f} per km2")
p=T.pas; show("old rules (sun only)",(p==1)&(T.area>=.08)&(T.share<=.08)&~T.low5.astype(bool)); show("pass 1",p==1); show("pass 1+2",p<=2); show("all",p>0)
for a,z in ((.08,4),(.05,5),(.08,5),(.12,5),(.08,6)): show(f"1+3+shade a {a} z {z}",(p!=2)|((T.area>=a)&(T.z>=z)))
