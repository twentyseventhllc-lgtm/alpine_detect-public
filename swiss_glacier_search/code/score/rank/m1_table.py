"""m1_table.py: first score from the numbers of the spot table alone. Fit: painted things (found) against real things; people and known pieces are never in the fit."""
from things import *
import time; from sklearn.ensemble import HistGradientBoostingClassifier as H
t0=time.time(); T=pd.read_pickle(O+"things.pkl"); T=T[T.zone!="C"].copy(); A=pd.read_pickle(O+"ptable.pkl"); M=pd.read_csv(S+"/search/score/people/people.csv")
k=cKDTree(M[["E","N"]].values); d,i=k.query(T[["E","N"]].values); 
Z=pd.read_pickle(O+"spots.pkl"); kz=k.query(Z[["E","N"]].values); hit=Z[(kz[0]<.7)].assign(m=kz[1][kz[0]<.7]); T["known"]=(d<8); T["hit"]=T.index.isin(hit.g)          # hit = thing that holds the spot of a marked person or piece
F="n area amax lmax wmax nir_max nir_w top share NIR R G B bgq fill span n15 n40 alike nr gr br nv qabs qtop vis".split()
def fold(E,N,seed,k=5,c=2000.):
    b=(np.floor(E/c)*7919+np.floor(N/c)).astype(np.int64); u,j=np.unique(b,return_inverse=True); return (np.random.RandomState(seed).permutation(len(u))%k)[j]
bg=T[~T.known]; X=pd.concat([A[F],T[F]]).astype(float).values; y=np.r_[np.ones(len(A)),np.zeros(len(T))]; use=np.r_[np.ones(len(A),bool),~T.known.values]; Ex=np.r_[A.E,T.E]; Nx=np.r_[A.N,T.N]; Q=np.zeros(len(X)); reps=3
for s in range(reps):
    f=fold(Ex,Nx,s)
    for q in range(5):
        tr=(f!=q)&use; w=np.where(y[tr]==1,(y[tr]==0).sum()/y[tr].sum()*.1,1.); c=H(max_iter=150,learning_rate=.07,max_leaf_nodes=10,l2_regularization=5.,min_samples_leaf=25,random_state=s).fit(X[tr],y[tr],sample_weight=w); Q[f==q]+=c.decision_function(X[f==q])/reps
    print("run",s,round(time.time()-t0,1),"s",flush=True)
A["s1"]=Q[:len(A)]; T["s1"]=Q[len(A):]; T.to_pickle(O+"things_s1.pkl"); A.to_pickle(O+"ptable_s1.pkl"); M["thing"]=-1; q=hit.drop_duplicates("m").set_index("m").g; M.loc[q.index,"thing"]=q.values
srt=np.sort(T.s1.values)[::-1]
Mh=M[(M.thing>=0)&M.thing.isin(T.index)].copy(); Mh["s1"]=T.s1.reindex(Mh.thing.values).values; Mh["rank"]=[int((srt>x).sum()) for x in Mh.s1]; Mh.to_pickle(O+"people_s1.pkl"); print("marked people and gear with a thing in zone A or B:",len(Mh),"of",len(M))
ut=Mh.drop_duplicates("thing")
for n in (1000,2000,3000,5000,8000,12000,20000):
    c=srt[n]; p=Mh[Mh.kind=="person"]; ic=p[p.surface!="rock beside ice"]; ro=p[p.surface=="rock beside ice"]; up=ut[ut.kind=="person"]
    print(f"top {n}: zone A {int((T[T.zone=='A'].s1>c).sum())} B {int((T[T.zone=='B'].s1>c).sum())} | painted {np.mean(A.s1>c)*100:.0f}% (sun {np.mean(A[A.light=='sun'].s1>c)*100:.0f}) | people on ice {np.mean(ic.s1>c)*100:.0f}% of {len(ic)}, rock {np.mean(ro.s1>c)*100:.0f}% of {len(ro)}, things with people {np.mean(up.s1>c)*100:.0f}% of {len(up)}")
print("by kind",{n:{k:round(float((g.s1>srt[n]).mean()),2) for k,g in A.groupby("kind")} for n in (3000,8000)}); print("by clothing",{n:{k:round(float((g.s1>srt[n]).mean()),2) for k,g in A.groupby("clothing")} for n in (3000,8000)}); print("by surface",{n:{k:round(float((g.s1>srt[n]).mean()),2) for k,g in A.groupby("surface")} for n in (3000,8000)}); print("by light",{n:{k:round(float((g.s1>srt[n]).mean()),2) for k,g in A.groupby("light")} for n in (3000,8000)})
print(Mh[Mh.kind!="person"][["party","kind","surface","E","N","rank","thing_area","thing_nir_max","thing_NIR","thing_R","thing_G"]].to_string()); print(Mh[(Mh.kind=="person")].sort_values("rank").tail(25)[["party","surface","rank","thing_area","thing_nir_max","thing_NIR","thing_R","thing_G","thing_n15","thing_n40","fair_sample"]].to_string())
