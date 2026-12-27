"""rank46.py: the two scores for one table of a run (one year, one file type). Used by rank_year.py.
infrared list: spots -> first score of every spot -> things (3 m) -> score of the things from the table -> best NMAX -> measurements in the raw window -> second score
colour list:   the same with the values of the colour finder, one score only (table + window), because these lists are short
All scores come from models that have not seen the place (2 km blocks); known people and gear and the things that look most like cloth are not used as examples of false alarms."""
from base46 import *; import painted46 as PT; from fetch46 import get,name,fetch; from meas46 import measure
# values that depend on the light of the place, the file or the painting and not on cloth or stone stay out of the scores (absolute brightness, noise, edge of the picture)
RAW="edge15 cpk cmed rN rR rG rB uN uR uG uB rV uV tN_e tV_e tq_hi tq_1hi q1lo qelo Nlo1 Vlo1 Vhi1 Vsd qsd wa1 wa2 wae sh1 sh2 she tnr tgr enr egr tgr_e tbr_e csd snr closed sat rmax rmin p6 pb4 pa hot2 cut0 cut1 cut2 Vlo Nlo sol el".split()
CRAW="c_p c_z c_ch c_p1 c_p2 c_p95 c_p99 c_same c_rY c_uY c_tYe c_n6 c_nb4 c_a2 c_rR c_rG c_rB c_uR c_uG c_uB c_sat c_esat c_eRG c_eBG c_1RG c_1BG c_tRG c_tBG c_sh1 c_sh2 c_she c_lo1 c_hi1 c_lo c_hi c_Ysd c_sharp c_sol c_el".split()
CTAB="area length width fill z s hc hs net R G B bright n15c opp ownc ng edge15".split(); CNIR="rN uN tN_e tq_hi tq_1hi cmed cpk Nlo Nlo1 tnr enr wa1 wa2 wae qsd".split()
def known(T,M,rad=8.):
    """true where a marked person or piece of gear is near (column rad of M: own radius, for areas full of gear)"""
    k=np.zeros(len(T),bool)
    if M is None or not len(M): return k
    P=T[["E","N"]].values; r=M.rad.fillna(rad).values if "rad" in M else np.full(len(M),rad)
    for q in np.unique(r): d,_=cKDTree(M[["E","N"]].values[r==q]).query(P); k|=d<q
    return k
def first_spots(D,H,M,cutq=.01,seeds=(0,1),say=True):
    """first score of every spot; D real spots, H spots of the painted windows (hit marks those on the painted thing). Returns scores and the level below which only cutq of the painted spots lie"""
    p=H.hit.values; a=np.zeros(len(H)); A=H[p].reset_index(drop=True); B=pd.concat([D,H[~p]],ignore_index=True) if (~p).any() else D; use=np.r_[~known(D,M),np.zeros(int((~p).sum()),bool)]; sa,sb=cv(A,B,SF,seeds=seeds,use=use,log="spots" if say else None); a[p]=sa; a[~p]=sb[len(D):]; return a,sb[:len(D)],float(np.quantile(sa,cutq))
def painted_things(H,a,c,D,b,key=("pid","pv"),P=None,inner=7.):
    """the painted things as the search would list them: join inside the window, neighbours outside the window from the real table"""
    k=a>=c; H=H[k].reset_index(drop=True); a=a[k]; kd=b>=c; X=D[["E","N"]].values[kd]; sx=b[kd]; K=cKDTree(X); R=[]; mt=P.set_index(["pid","pv"])[["E","N"]]; own=[]
    for (i,v),ix in H.groupby(["pid","pv"]).indices.items():
        w=H.iloc[ix]; s=a[ix]; h=w.hit.values
        if not h.any(): continue
        g=join(w.E.values,w.N.values,s) if len(w)>1 else np.zeros(1,int); T=things(w,s,g); j=int(g[np.argmax(np.where(h,s,-99))]); T=T[np.unique(g)==j] if len(T)>1 else T; e,n=mt.loc[(i,v)].values; z=np.asarray(K.query_ball_point([e,n],52.),int); o=z[(abs(X[z,0]-e)>inner)|(abs(X[z,1]-n)>inner)] if len(z) else z
        T=crowd(T,np.vstack([w[["E","N"]].values,X[o]]),np.r_[s,sx[o]]); T["pid"]=i; T["pv"]=v; R.append(T); own.append(w[g==j].assign(pid=i,pv=v,s0=s[g==j]))
    A=pd.concat(R,ignore_index=True); return cap(A),pd.concat(own,ignore_index=True)
NB=("c15","c40","cal")
def first_things(A,T,use,seeds=(0,1)):
    """score of the things from the table: mean of a model with and one without the neighbours (a strong thing in a crowded place must get its photo too)"""
    a=np.zeros(len(A)); t=np.zeros(len(T)); k=dict(iters=250,lr=.05,leaves=20,msl=12,wpos=.3,maxf=.5,use=use)
    for F in (TF,[f for f in TF if f not in NB]): x,y=cv(A,T,F,seeds=seeds,**k); a+=(x-y.mean())/y.std(); t+=(y-y.mean())/y.std()
    return a,t
def ir_first(tag,pset,M=None,nmax=4000,say=True):
    """-> real things T (with s1, r1), spots of the things, painted things A (s1, r1), their spots"""
    t0=time.time(); D=read_ir(tag); H,_=PT.hits(pset["name"]); P=PT.meta(pset["name"]); P=P[pset["pick"](P)]; H=H.merge(P[["pid","pv"]],on=["pid","pv"]); a,b,c=first_spots(D,H,M,say=say); print(tag,len(D),"spots; painted spots",int(H.hit.sum()),"of",H[H.hit][["pid","pv"]].drop_duplicates().shape[0],"things; level",round(c,2),"real spots above",int((b>=c).sum()),round(time.time()-t0,1),"s",flush=True)
    k=b>=c; Z=D[k].reset_index(drop=True); z=b[k]; g=join(Z.E.values,Z.N.values,z); T=cap(crowd(things(Z,z,g),Z[["E","N"]].values,z)); T["file"]="nrgb"; Z["g"]=g; Z["s0"]=z; A,own=painted_things(H,a,c,D,b,P=P,inner=PT.INNER[pset["name"]]); A=A.drop(columns=["flight"]).merge(P[["pid","pv","flight","file","kind","clothing","light","surface","true_area"]],on=["pid","pv"]); print("things",len(T),"in zone A",int(T.A.sum()),"; painted things",len(A),"of",len(P),round(time.time()-t0,1),"s",flush=True)
    sa,sn=first_things(A,T,~known(T,M)); A["s1"]=sa; T["s1"]=sn; T["r1"]=T.s1.rank(ascending=False,method="first").astype(int); q=np.sort(sn)[::-1]; A["r1"]=[int((q>x).sum())+1 for x in sa]; T["known"]=known(T,M); print("first score",round(time.time()-t0,1),"s; painted within the first",{n:round(float((A.r1<=n).mean()),3) for n in (500,1000,2000,3500,5000,7000,10000,15000,20000)},flush=True); return T,Z,A,own
def col_first(tag,pset,M=None,file=None):
    """colour list: real things of the colour finder and painted ones found by it"""
    C=pd.concat([read_col(t) for t in ([tag] if isinstance(tag,str) else tag)],ignore_index=True); C["file"]=C.file.fillna("nrgb"); C=C[C.file==file].reset_index(drop=True) if file else C; _,H=PT.hits(pset["name"]); P=PT.meta(pset["name"]); P=P[pset["pick"](P)]; H=H.merge(P[["pid","pv"]],on=["pid","pv"])
    def group(w):
        g=join(w.E.values,w.N.values,w.w.values) if len(w)>1 else np.zeros(len(w),int); w=w.assign(g=g); o=w.sort_values("w",ascending=False,kind="stable"); T=o.drop_duplicates("g").set_index("g").sort_index(); T["ng"]=np.minimum(w.groupby("g").size(),4); T["at"]=w.groupby("g").area.sum(); return T,w
    T,Z=group(C); R=[]; own=[]
    for (i,v),ix in H.groupby(["pid","pv"]).indices.items():
        w=H.iloc[ix].reset_index(drop=True)
        if not w.hit.any(): continue
        t,w=group(w); j=w[w.hit].sort_values("w",ascending=False).g.iloc[0]; R.append(t.loc[[j]].assign(pid=i,pv=v)); own.append(w[w.g==j].assign(pid=i,pv=v))
    A=pd.concat(R,ignore_index=True).drop(columns=["flight","file"],errors="ignore").merge(P[["pid","pv","flight","file","kind","clothing","light","surface","true_area"]],on=["pid","pv"]); T["file"]=T.file.fillna("nrgb") if "file" in T else "nrgb"; T["flight"]=T.flight.astype(str).str.replace(":rgb",""); T["known"]=known(T,M); print(tag,"colour spots",len(C),"things",len(T),"in zone A",int(T.A.sum()),"; painted things found by colour",len(A),"of",len(P),flush=True); return T,Z,A,pd.concat(own,ignore_index=True)
def sig(T): return [f"{f}/{int(round(e*100))}_{int(round(n*100))}|{int(k)}" for f,e,n,k in zip(T.flight,T.E,T.N,T.ng)]
def measure_all(T,Z,store,lim,painted=False,hue=False):
    """window measurements of the things (kept in store, finished ones are not repeated). T needs file, flight, E, N, pas (infrared); Z spots with g (real) or pid, pv (painted)"""
    t0=time.time(); T=T.copy(); T["sig"]=[f"{int(a)}_{int(b)}|{k}" for a,b,k in zip(T.pid,T.pv,sig(T))] if painted else sig(T); old=pd.read_pickle(store) if os.path.exists(store) else pd.DataFrame(dict(sig=[])); have=set(old.sig); J=T[~T.sig.isin(have)]
    if not painted: J=J[[os.path.exists(name(a,b,c,d)) for a,b,c,d in zip(J.flight,J.file,J.E,J.N)]]
    G=(Z.groupby(["pid","pv"]) if painted else Z.groupby("g")).indices; V=Z[["E","N","area","length","width"]].astype(float).values; s0=Z.s0.values if "s0" in Z else None; R=[]
    for r in J.itertuples():
        if time.time()-t0>lim: break
        try:
            ix=G[(r.pid,r.pv)] if painted else G[r.Index]
            if s0 is not None: ix=ix[s0[ix]>=r.s0-GOOD]                    # only the spots that count
            d=PT.get(r.pid,r.pv) if painted else get(r.flight,r.file,r.E,r.N); z=measure(d,V[ix].tolist(),r.E,r.N,int(getattr(r,"pas",1)),float(r.hue) if hue else np.nan); z["sig"]=r.sig; R.append(z)
        except Exception as x: print("ERR",r.sig,repr(x)[:100])
    new=pd.concat([old,pd.DataFrame(R)],ignore_index=True); new.to_pickle(store); print(os.path.basename(store),"new",len(R),"of",len(J),"; stored",len(new),round(time.time()-t0,1),"s",flush=True); return T.merge(new,on="sig",how="left",suffixes=("","_m")).set_index(T.index)
def second(A,X,F,M=None,drop=.06,seeds=(0,1,2),iters=200,lr=.05,leaves=16,msl=12,wpos=.3,maxf=.4,first=None):
    """second score: mean of a model with and one without the neighbours; the unknown things that look most like cloth (share drop) are not used as examples of false alarms"""
    k=dict(iters=iters,lr=lr,leaves=leaves,msl=msl,wpos=wpos,maxf=maxf); use=~X.known.values; _,s=cv(A,X,F,seeds=(0,),use=use,**k); use=use&((-s).argsort().argsort()>=int(drop*len(X))); a=np.zeros(len(A)); t=np.zeros(len(X))
    for G in (F,[f for f in F if f not in NB2]): x,y=cv(A,X,G,seeds=seeds,use=use,**k); a+=x/2; t+=y/2
    return a,t
NB2=("c15","c40","cal","p6","pb4","pa","hot2","share")
# ---------------------------------------------------------------- colour lists
CF="area length width fill z s net bright n15c opp ownc ng edge15".split()+"c_p c_z c_ch c_p1 c_p2 c_p95 c_p99 c_same c_rY c_uY c_tYe c_n6 c_nb4 c_a2 c_sat c_esat c_eRG c_eBG c_1RG c_1BG c_sh1 c_sh2 c_she c_lo1 c_hi1 c_lo c_hi c_Ysd c_sharp c_sol c_el".split()+CNIR
def second_colour(X,B,seeds=(0,1,2,3),iters=120,lr=.06,leaves=6,msl=12,wpos=.3,wold=.5,drop=.06,F=CF):
    """score of the colour lists. The painted things found by colour are few (20 to 80 per file type), so all lists (column list) are trained together; inside every list painted and real things carry the same share of weight, so nothing that only tells the lists or years apart can help. B.own = False: painted things of another year with the same file type (together share wold of the weight).
    The direction of the colour itself is left out on purpose: painted clothing is mostly red among the finds, and yellow, green or violet things must not lose for that"""
    from sklearn.ensemble import HistGradientBoostingClassifier as Hb; XP=B[F].astype("float32").values; XN=X[F].astype("float32").values; use=~X.known.values; E=np.r_[B.E.values,X.E.values]; Q=np.r_[B.N.values,X.N.values]
    def one(use,seeds):
        sp=np.zeros(len(B)); sn=np.zeros(len(X))
        for s in seeds:
            f=fold(E,Q,s); fp,fn=f[:len(B)],f[len(B):]
            for q in range(5):
                i=np.nonzero((fn!=q)&use)[0]; j=np.nonzero(fp!=q)[0]; w=np.zeros(len(j))
                for l in np.unique(X.list.values):
                    n=(X.list.values[i]==l).sum(); k=B.list.values[j]==l; o=k&B.own.values[j]; p=k&~B.own.values[j]
                    if p.any() and o.any(): w[o]=n*wpos*(1-wold)/o.sum(); w[p]=n*wpos*wold/p.sum()
                    elif k.any(): w[k]=n*wpos/k.sum()
                w=np.minimum(w,8.); c=Hb(max_iter=iters,learning_rate=lr,max_leaf_nodes=leaves,l2_regularization=5.,min_samples_leaf=msl,max_features=.4,random_state=s,early_stopping=False).fit(np.vstack([XP[j],XN[i]]),np.r_[np.ones(len(j)),np.zeros(len(i))],sample_weight=np.r_[w,np.ones(len(i))])
                if (fp==q).any(): sp[fp==q]+=c.decision_function(XP[fp==q])/len(seeds)
                if (fn==q).any(): sn[fn==q]+=c.decision_function(XN[fn==q])/len(seeds)
        return sp,sn
    _,s=one(use,(0,1)); use=use&((-s).argsort().argsort()>=int(drop*len(X))); return one(use,seeds)
