"""c3_crowd.py: how often do random places in zones A and B have many other spots around, and how many painted things survive the cut there"""
from things import *
from icenow import on
rng=np.random.default_rng(3); D=spots(); K=cKDTree(D[["E","N"]].values); C=[l.split() for l in open(S+"/search/out/nirsweep_2025.done") if l.strip()]; C=np.array([(float(a),float(b)) for a,b,f,k in C if f!="none" and float(k)>.036]); i=rng.integers(len(C),size=400000); P=C[i]+rng.uniform(0,200,(len(i),2)); a=on(P[:,0],P[:,1],0); b=on(P[:,0],P[:,1],6)&~a; bins=[-1,0,6,12,24,48,1e9]; lab=["0","1-6","7-12","13-24","25-48",">48"]; H={}
for z,m in (("A",a),("B",b)):
    Q=P[m][:30000]; n=np.array(K.query_ball_point(Q,40.,return_length=True)); H[z]=np.histogram(n,bins=np.array(bins)+.5)[0]/len(Q); print("zone",z,len(Q),"random places; other spots within 40 m:",dict(zip(lab,H[z].round(3))),"median",int(np.median(n)))
A=pd.read_pickle(O+"pranked.pkl"); A["c"]=pd.cut(A.n40,bins=np.array(bins)+.5,labels=lab); t=A.groupby("c",observed=False).ok.agg(["size","mean"]); print("painted (found) by number of other spots within 40 m, share above the cut"); print(t.round(2).T.to_string()); g=A[A.surface.isin(["debris","rock"])]; u=g.groupby("c",observed=False).ok.agg(["size","mean"]); print("only on debris and rock"); print(u.round(2).T.to_string())
for z in "AB": print("expected share above the cut in zone",z,"with the painted things of debris and rock:",round(float((H[z]*u["mean"].fillna(0).values).sum()),2),"| with all painted things:",round(float((H[z]*t["mean"].fillna(0).values).sum()),2))
X=pd.read_pickle(O+"ranked.pkl"); T=pd.read_pickle(O+"things_f.pkl")
for z in "AB": q=T[T.zone==z]; k=X[(X.zone==z)&(X["rank"]<=3030)]; print("zone",z,"things",len(q),"on the sheets",len(k),"| things with more than 12 others within 40 m: all",round((q.n40>12).mean(),2),"on the sheets",round((k.n40>12).mean(),2))
k=X[X["rank"]<=3030]; print("on the sheets with the edge of the picture within .5 m:",int((k.edge<.5).sum()),"| in deep shade:",int((k.tV<.12).sum()))
