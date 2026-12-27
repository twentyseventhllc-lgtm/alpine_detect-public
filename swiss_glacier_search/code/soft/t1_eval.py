import sys,glob; S="/data/glacier_work"; sys.path[:0]=[S+"/search/soft",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd; from icenow import on
O=S+"/search/soft/"; T=pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(O+"t1_[01].pkl"))]).reset_index(drop=True); m=pd.read_csv(S+"/search/score/people/people.csv"); m=m[(m.kind=="person")&(m.surface!="rock beside ice")].copy(); m["cell"]=[f"{f} {int(e//200*200)} {int(n//200*200)}" for f,e,n in zip(m.flight,m.E,m.N)]; have=set(T.cell); m=m[m.cell.isin(have)]
print(len(have),"cells",len(m),"people",len(T),"patches; seconds per cell",T.groupby("cell").dt.first().mean().round(2)); T["ice"]=on(T.E.values,T.N.values,0); km=0.
for c in have:
    e,n=map(int,c.split()[1:]); gx,gy=np.meshgrid(np.arange(e+5,e+200,10),np.arange(n+5,n+200,10)); km+=float(on(gx.ravel().astype(float),gy.ravel().astype(float),0).mean())*.04
near=np.zeros(len(T),bool); D={}
for c,q in m.groupby("cell"):
    ix=np.nonzero(T.cell.values==c)[0]; P=T.iloc[ix]
    for z in q.itertuples(): d=np.hypot(P.E.values-z.E,P.N.values-z.N); near[ix[d<3]]=True; D[z.Index]=(ix[d<=.7])
def show(name,k):
    k=np.asarray(k); s=set(np.nonzero(k)[0]); g=pd.Series({i:any(j in s for j in v) for i,v in D.items()}); fa=m.fair_sample.str.startswith("yes"); fb=fa|m.fair_sample.str.startswith("party"); sf=" ".join(f"{a} {int(g[m.index[m.surface==a]].sum())}/{int((m.surface==a).sum())}" for a in ("snow","clean ice","dirty ice","debris")); o=int((k&~near&T.ice.values).sum()); print(f"{name:46s} people {g.mean()*100:.0f}% ({sf}) | fair {g[m.index[fa]].mean()*100:.0f}% of {int(fa.sum())}, with parties {g[m.index[fb]].mean()*100:.0f}% of {int(fb.sum())} | others on ice {o} = {o/km:.0f} per km2")
p=T.pas; old=(p==1)&(T.area>=.08)&(T.share<=.08)&~T.low5; show("old rules",old); show("pass 1, area .08",(p==1)&(T.area>=.08)); show("pass 1, area .04",p==1); show("pass 1 + 2 (shade)",p<=2); show("pass 1 + 3 (snow)",p!=2); show("all",p>0); print("km2 of ice",round(km,2)); print(T[T.ice].pas.value_counts().to_dict())
g=T[near&(T.pas==3)]; print("snow pass near people\n",g[["area","length","nir_r","NIR","R","G","B","ground","share"]].describe().loc[["min","50%","max"]].round(2).to_string()); o=T[~near&T.ice&(T.pas==3)]; print("snow pass others\n",o[["area","length","nir_r","NIR","R","G","B","ground","share"]].describe(percentiles=[.1,.5,.9]).round(2).to_string())
