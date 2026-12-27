"""m2_variants.py: which values of the table may be used? Compare the pass rates of painted things and of real people at the same cut"""
from things import *
import time; from sklearn.ensemble import HistGradientBoostingClassifier as H; from m1fold import fold
t0=time.time(); T=pd.read_pickle(O+"things_s1.pkl"); A=pd.read_pickle(O+"ptable_s1.pkl"); M=pd.read_pickle(O+"people_s1.pkl")
for d in (T,A): d["c15"]=np.maximum(d.n15-6,0); d["c40"]=np.maximum(d.n40-12,0); d["cal"]=np.maximum(d.alike-8,0)
base="amax lmax wmax fill nir_max nir_w top NIR R G B bgq nr gr br nv qabs qtop vis".split()
V={"a all as before":base+"n area span share n15 n40 alike".split(),"b capped, no n/span":base+"share c15 c40 cal".split(),"c no neighbours at all":base+["share"],"d no neighbours, no share":base,"e capped, no share":base+"c15 c40 cal".split(),"f capped, no blue":[x for x in base if x not in("B","br")]+"share c15 c40 cal".split()}
Ex=np.r_[A.E,T.E]; Nx=np.r_[A.N,T.N]; y=np.r_[np.ones(len(A)),np.zeros(len(T))]; use=np.r_[np.ones(len(A),bool),~T.known.values]; f=fold(Ex,Nx,0); rng=np.random.RandomState(0); sub=np.r_[np.ones(len(A),bool),rng.rand(len(T))<.5]
for name,F in V.items():
    X=pd.concat([A[F],T[F]]).astype(float).values; Q=np.zeros(len(X))
    for q in range(5):
        tr=(f!=q)&use&sub; w=np.where(y[tr]==1,(y[tr]==0).sum()/y[tr].sum()*.1,1.); c=H(max_iter=120,learning_rate=.08,max_leaf_nodes=10,l2_regularization=5.,min_samples_leaf=25,random_state=0).fit(X[tr],y[tr],sample_weight=w); Q[f==q]=c.decision_function(X[f==q])
    a,t=Q[:len(A)],pd.Series(Q[len(A):],T.index); srt=np.sort(t.values)[::-1]; T["v_"+name[0]]=t; A["v_"+name[0]]=a; p=M[M.kind=="person"]; s=t.reindex(p.thing.values).values; ic=(p.surface!="rock beside ice").values; up=p.drop_duplicates("thing"); us=t.reindex(up.thing.values).values; ui=(up.surface!="rock beside ice").values; br=[int((srt>t[x]).sum()) for x in M[M.party=="Breithorn band"].thing]
    print("==",name,round(time.time()-t0),"s")
    for n in (1500,3000,5000,8000,12000): c_=srt[n]; zz=T.zone.values; print(f"  top {n}: A {int((t.values[zz=='A']>c_).sum())} | painted {np.mean(a>c_)*100:.0f}% | things with people: ice {np.mean(us[ui]>c_)*100:.0f}% of {ui.sum()}, rock {np.mean(us[~ui]>c_)*100:.0f}% of {(~ui).sum()} | people: ice {np.mean(s[ic]>c_)*100:.0f}% rock {np.mean(s[~ic]>c_)*100:.0f}%")
    print("  Breithorn ranks",br,flush=True)
T.to_pickle(O+"things_v.pkl"); A.to_pickle(O+"ptable_v.pkl")
