"""d1_diff.py: people against painted things (sun, whole and half), value by value; which people rank low"""
from things import *
T=pd.read_pickle(O+"things_s1.pkl"); A=pd.read_pickle(O+"ptable_s1.pkl"); M=pd.read_pickle(O+"people_s1.pkl"); p=M[(M.kind=="person")].drop_duplicates("thing"); q=T.loc[p.thing.values].copy(); q["surface"]=p.surface.values; q["party"]=p.party.values; q["rank"]=p["rank"].values; q["fair"]=p.fair_sample.values
F="n area amax lmax wmax fill nir_max nir_w top share NIR R G B bgq nr gr br nv qabs qtop span n15 n40 alike".split(); a=A[(A.light=="sun")&A.kind.isin(["whole","half"])]
for name,s in (("ice+debris",["clean ice","dirty ice","debris"]),("snow",["snow"])):
    u=q[q.surface.isin(s)]; v=a[a.surface.isin(s)]; bg=T[(T.zone=="A")&~T.known]; print("==",name,"people things",len(u),"painted",len(v)); R=[]
    for f in F: x,y=u[f].values,v[f].values; auc=(np.searchsorted(np.sort(y),x,"left")+np.searchsorted(np.sort(y),x,"right")).mean()/2/len(y); R.append((f,*np.quantile(x,[.1,.5,.9]),*np.quantile(y,[.1,.5,.9]),auc,*np.quantile(bg[f],[.1,.5,.9])))
    print(pd.DataFrame(R,columns="value p10 p50 p90 paint10 paint50 paint90 AUC bg10 bg50 bg90".split()).round(2).to_string())
u=q[q.surface!="rock beside ice"].sort_values("rank"); print(u[["party","surface","zone","rank"]+F].round(2).to_string())
