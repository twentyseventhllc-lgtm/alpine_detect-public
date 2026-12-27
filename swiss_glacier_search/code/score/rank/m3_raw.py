"""m3_raw.py [save]: second score = table values + photo measurements, only for things in the list of the first score"""
from things import *
import time,glob; from sklearn.ensemble import HistGradientBoostingClassifier as H; from m1fold import fold
t0=time.time()
def load_real(tab="things_v.pkl"):
    T=pd.read_pickle(O+tab); T["sig"]=[f"{f}/{int(round(e*100))}_{int(round(n*100))}|{k}|{a:.2f}" for f,e,n,k,a in zip(T.flight,T.Eb,T.Nb,T.n,T.area)]; R=pd.concat([pd.read_pickle(f) for f in glob.glob(O+"rmeas_?.pkl")]).drop_duplicates("sig").set_index("sig"); return T.join(R,on="sig",how="inner",rsuffix="_m")
TAB="amax lmax wmax fill nir_max nir_w top NIR R G B bgq nr gr br nv qabs qtop vis share c15 c40 cal".split()
RAW="edge inval cpk cmed rN rR rG rB uN uR uG uB rV uV tq q1 qe q1lo qelo qehi tq_hi tq_1hi Nlo1 Vlo1 Vhi1 Vsd qsd sh1 sh2 she wa1 wa2 wae hot patch patchbig patcharea c99 tnr tgr enr egr tgr_e tbr_e csd snr closed sat rmax rmin eV tV".split()
def scores(A,X,F,use,seeds=(0,1,2),iters=160,sub=1.):
    Z=pd.concat([A[F],X[F]]).astype(float).values; y=np.r_[np.ones(len(A)),np.zeros(len(X))]; Ex=np.r_[A.E,X.E]; Nx=np.r_[A.N,X.N]; Q=np.zeros(len(Z)); u=np.r_[np.ones(len(A),bool),use]
    for s in seeds:
        f=fold(Ex,Nx,s)
        for q in range(5):
            tr=(f!=q)&u; w=np.where(y[tr]==1,(y[tr]==0).sum()/y[tr].sum()*.3,1.); c=H(max_iter=iters,learning_rate=.06,max_leaf_nodes=9,l2_regularization=5.,min_samples_leaf=20,max_features=.4,random_state=s).fit(Z[tr],y[tr],sample_weight=w); Q[f==q]+=c.decision_function(Z[f==q])/len(seeds)
    return Q[:len(A)],Q[len(A):]
def report(A,X,sa,sx,M,tops=(500,1000,2000,3000,4000),tot=None):
    srt=np.sort(sx)[::-1]; s=pd.Series(sx,X.index); p=M[(M.kind=="person")&M.thing.isin(X.index)]; ic=(p.surface!="rock beside ice").values; v=s.reindex(p.thing.values).values; u=p.drop_duplicates("thing"); uv=s.reindex(u.thing.values).values; ui=(u.surface!="rock beside ice").values
    for n in tops:
        if n>=len(srt): break
        c=srt[n]; print(f"  top {n}: A {int((sx[X.zone.values=='A']>c).sum())} | painted {np.mean(sa>c)*100:.1f}% sun {np.mean(sa[A.light.values=='sun']>c)*100:.1f}% | things with people: ice {np.mean(uv[ui]>c)*100:.0f}% of {ui.sum()}, rock {np.mean(uv[~ui]>c)*100:.0f}% of {(~ui).sum()} | people: ice {np.mean(v[ic]>c)*100:.0f}% of {ic.sum()}, rock {np.mean(v[~ic]>c)*100:.0f}% of {(~ic).sum()}")
    print("  Breithorn ranks",[int((srt>s[x]).sum()) for x in M[M.party=="Breithorn band"].thing if x in s.index],flush=True)
if __name__=="__main__":
    X=load_real(); A=pd.read_pickle(O+"ptable_v.pkl").merge(pd.read_pickle(O+"pmeas.pkl"),on=["id","v"],suffixes=("","_m")); M=pd.read_pickle(O+"people_s1.pkl"); print(len(X),"real things measured,",len(A),"painted",round(time.time()-t0,1),"s"); fr=(~X.known).values
    for name,F in {"table only":TAB,"table+photo":TAB+RAW,"photo only":RAW,"no absolute brightness, no neighbours":[f for f in TAB+RAW if f not in ("eV","tV","q1","qe","q1lo","qelo","qehi","bgq","c15","c40","cal","share","hot","patch","patchbig","patcharea","c99")]}.items():
        sa,sx=scores(A,X,F,fr,seeds=(0,)); print("==",name,len(F),"values",round(time.time()-t0),"s"); report(A,X,sa,sx,M)
