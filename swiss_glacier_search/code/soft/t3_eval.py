import glob,numpy as np,pandas as pd; S="/data/glacier_work"; O=S+"/search/soft/"
T=pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(O+"t3_[01].pkl"))],ignore_index=True); ids=np.concatenate([np.loadtxt(f,int,ndmin=1) for f in sorted(glob.glob(O+"t3_[01].ids"))]); P=pd.read_csv(S+"/search/score/paint/painted.csv"); P=P[P.id.isin(ids)].copy(); W=len(ids); print(W,"windows"); R=[]
for sm in (1.5,2.,2.5,3.):
    for kz in (4.,5.,6.):
        for am in (.05,.08,.12,.2):
            for zt in (0,8,10):
                q=T[(T.sm==sm)&(T.kz==kz)&(T.area>=am)&(T.ztop>=zt)]; f=len(q[q.v<0])/W/196e-6; h=q[(q.v>=0)&(q.hit>.3)][["id","v"]].drop_duplicates(); h["f"]=1; g=P.merge(h,on=["id","v"],how="left").fillna({"f":0}); R.append((sm,kz,am,zt,g.f.mean()*100,*(g[g.kind==k].f.mean()*100 for k in ("whole","half","bundle","torn")),f))
R=pd.DataFrame(R,columns="smooth kz area ztop found whole half bundle torn false_km2".split())
for lim in (100,300,600,1000,2000,4000): print("false at most",lim,"per km2:"); print(R[R.false_km2<=lim].sort_values("found",ascending=False).head(3).round(2).to_string(index=False,header=lim==100))
