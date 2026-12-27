"""s1.py: first score of all things in zones A and B from the table values (mean of two versions, three seeds, always from models that did not see the place) -> things_f.pkl, ptable_f.pkl, people_f.pkl
people and known pieces are never in the fit. Neighbours count only above a dozen within 40 m (6 within 15 m, 8 alike), so that a party or scattered remains are not punished."""
from things import *
import time; from sklearn.ensemble import HistGradientBoostingClassifier as H; from m1fold import fold
base="amax lmax wmax fill nir_max nir_w top NIR R G B bgq nr gr br nv qabs qtop vis".split(); VB=base+"share c15 c40 cal".split(); VE=base+"c15 c40 cal".split()
def cap(d): d["c15"]=np.maximum(d.n15-6,0); d["c40"]=np.maximum(d.n40-12,0); d["cal"]=np.maximum(d.alike-8,0); return d
def people(T,Z):
    M=pd.read_csv(S+"/search/score/people/people.csv"); k=cKDTree(M[["E","N"]].values); d,_=k.query(T[["E","N"]].values); T["known"]=d<8; dz,iz=k.query(Z[["E","N"]].values); h=Z[dz<.7].assign(m=iz[dz<.7],d=dz[dz<.7]).sort_values("d").drop_duplicates("m").set_index("m"); M["thing"]=-1; M.loc[h.index,"thing"]=h.g.values; return T,M
if __name__=="__main__":
    t0=time.time(); T=pd.read_pickle(O+"things.pkl"); Z=pd.read_pickle(O+"spots.pkl"); T,M=people(T,Z); M["zone"]=[T.zone.get(i,"") if i>=0 else "" for i in M.thing]; print("marked people and gear:",len(M),"with a thing",int((M.thing>=0).sum()),"by zone",M.zone.value_counts().to_dict()); T=cap(T[T.zone!="C"].copy()); A=cap(pd.read_pickle(O+"ptable.pkl")); y=np.r_[np.ones(len(A)),np.zeros(len(T))]; use=np.r_[np.ones(len(A),bool),~T.known.values]; Ex=np.r_[A.E,T.E]; Nx=np.r_[A.N,T.N]; Q=np.zeros((2,len(y))); seeds=(0,1,2)
    for s in seeds:
        f=fold(Ex,Nx,s); rng=np.random.RandomState(s); sub=np.r_[np.ones(len(A),bool),rng.rand(len(T))<.5]
        for j,F in enumerate((VB,VE)):
            X=pd.concat([A[F],T[F]]).astype(float).values
            for q in range(5):
                tr=(f!=q)&use&sub; w=np.where(y[tr]==1,(y[tr]==0).sum()/y[tr].sum()*.1,1.); c=H(max_iter=120,learning_rate=.08,max_leaf_nodes=10,l2_regularization=5.,min_samples_leaf=25,random_state=s).fit(X[tr],y[tr],sample_weight=w); Q[j][f==q]+=c.decision_function(X[f==q])/len(seeds)
        print("run",s,round(time.time()-t0,1),"s",flush=True)
    s1=Q.mean(0); A["s1"]=s1[:len(A)]; T["s1"]=s1[len(A):]; srt=np.sort(T.s1.values)[::-1]; T["r1"]=T.s1.rank(ascending=False,method="first").astype(int); A["r1"]=[int((srt>x).sum()) for x in A.s1]; T["sig"]=[f"{f}/{int(round(e*100))}_{int(round(n*100))}|{k}|{a:.2f}" for f,e,n,k,a in zip(T.flight,T.Eb,T.Nb,T.n,T.area)]; T.to_pickle(O+"things_f.pkl"); A.to_pickle(O+"ptable_f.pkl"); M["r1"]=T.r1.reindex(M.thing).values; M.to_pickle(O+"people_f.pkl")
    p=M[(M.kind=="person")&M.zone.isin(["A","B"])]; ic=p[p.surface!="rock beside ice"]; ro=p[p.surface=="rock beside ice"]
    for n in (3000,5000,8000,10000,12000): print(f"top {n}: A {int((T[T.zone=='A'].r1<=n).sum())} B {int((T[T.zone=='B'].r1<=n).sum())} | painted {np.mean(A.r1<=n)*100:.1f}% | people ice {np.mean(ic.r1<=n)*100:.0f}% of {len(ic)}, rock {np.mean(ro.r1<=n)*100:.0f}% of {len(ro)}")
    print("Breithorn",M[M.party=="Breithorn band"].r1.tolist()); L=T.sort_values("r1"); N=int(sys.argv[1]) if len(sys.argv)>1 else 9000; q=L[(L.r1<=N)|L.index.isin(M.thing)]; q[["Eb","Nb","flight","zone"]].to_csv(O+"list2.csv",index=False); from fetch import name; print("list2",len(q),"windows to fetch",sum(not os.path.exists(name(f,e,n)) for f,e,n in zip(q.flight,q.Eb,q.Nb)))
