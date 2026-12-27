"""final.py [write]: final score (5 seeds), cut for about 3,000 real things, 250 painted controls, random order -> ranked.pkl, pranked.pkl, final.pkl, key_private.csv"""
from s2 import *
FINAL=[f for f in FIN if f not in("edge","inval","hot","patch","patchbig","patcharea","c99","share")]+["edge15","p6","pb4","pa","hot2","sh4"]; NCUT=int(os.environ.get("NCUT","3030")); NCTRL=250; SC=S+"/search/score/"
def main(write):
    X,A,M=load(); n1=int((pd.read_pickle(O+"things_f.pkl").r1<=NMAX).sum()); print(len(X),"real things measured of",n1,"| painted",len(A),round(time.time()-t0,1),"s")
    # crowd measures count only above a level that a party or a few scattered pieces reach themselves; the edge of the picture only within 1.5 m
    for d in (X,A): d["edge15"]=np.minimum(d.edge,1.5); d["p6"]=np.maximum(d.patch-6,0); d["pb4"]=np.maximum(d.patchbig-4,0); d["pa"]=np.maximum(d.patcharea-1.5,0); d["hot2"]=np.maximum(d.hot-.02,0); d["sh4"]=np.maximum(d.share-.04,0)
    use=(~X.known).values; _,s0=scores(A,X,FINAL,use,seeds=(0,1)); use=use&((-s0).argsort().argsort()>=250)          # the 250 unknown things that look most like clothing are not used as examples of false alarms
    sa,sx=scores(A,X,FINAL,use,seeds=(0,1,2,3,4)); sa=sa+.25*A.s1.values; sx=sx+.25*X.s1.values; print(len(FINAL),"values",round(time.time()-t0),"s"); ok,c=rep2(A,X,sa,sx,M,NCUT); X["s2"]=sx; A["s2"]=sa; X["rank"]=X.s2.rank(ascending=False,method="first").astype(int); A["ok"]=ok; A["rank"]=[int((sx>v).sum())+1 for v in sa]
    X.to_pickle(O+"ranked.pkl"); A.to_pickle(O+"pranked.pkl"); 
    for lo,hi in ((0,3000),(3000,5000),(5000,7000),(7000,9000),(9000,200000)):
        q=(A.r1>lo)&(A.r1<=hi); w=(X.r1>lo)&(X.r1<=hi)
        if w.any(): print(f"  first score {lo}-{hi}: painted {int(q.sum())}, kept {A.ok[q].mean()*100:.0f}% | real {int(w.sum())}, kept {(X.s2[w]>c).mean()*100:.0f}%")
    if not write: return X,A,M,c
    Q=X[X["rank"]<=NCUT].copy(); K=cKDTree(Q[["E","N"]].values); Mk=cKDTree(M[["E","N"]].values); a=A[A.ok].copy(); a=a[(K.query(a[["E","N"]].values)[0]>30)&(Mk.query(a[["E","N"]].values)[0]>30)]; rng=np.random.RandomState(20261226); a=a.iloc[rng.permutation(len(a))]; want=dict(whole=65,half=65,bundle=62,torn=58); C=[]; used=set(); print("painted things that may serve as controls",len(a),"in",a.id.nunique(),"windows",a.kind.value_counts().to_dict())
    for k in ("torn","bundle","half","whole"):          # rare kinds first; every window at most once; clothing as even as possible
        g=a[a.kind==k]; m=0; cnt={}
        while m<want[k]:
            z=g[~g.id.isin(used)]
            if not len(z): break
            z=z.assign(c=[cnt.get(x,0) for x in z.clothing]).sort_values("c",kind="stable"); r=z.iloc[0]; used.add(r.id); cnt[r.clothing]=cnt.get(r.clothing,0)+1; C.append(r.name); m+=1
        print("  controls",k,m,cnt)
    C=A.loc[C].copy(); Q["pid"]=-1; Q["pv"]=-1; C["pid"]=C.id; C["pv"]=C.v; col="flight E N Eb Nb zone n area amax lmax wmax NIR R G B nir_w nir_max top s2 r1 pid pv kind clothing fading surface light true_area".split()
    for z in (Q,C):
        for q in col:
            if q not in z: z[q]="" if q in("zone","kind","clothing","fading","surface","light") else np.nan
    p=M[M.thing>=0].groupby("thing").kind.agg(lambda k: "known "+"+".join(sorted(set(k)))+f" ({len(k)})"); Q["known_as"]=p.reindex(Q.index).fillna("").values; C["known_as"]=""; F=pd.concat([Q[col+["known_as"]],C[col+["known_as"]]],ignore_index=True); F=F.iloc[np.random.RandomState(7).permutation(len(F))].reset_index(drop=True); F["sheet"]=F.index//40; F["idx"]=F.index%40; F["score"]=F.s2.round(3); F["control"]=np.where(F.pid>=0,"yes","no"); F.to_pickle(O+"final.pkl")
    k=F[["sheet","idx","E","N","flight","score","control","zone","n","area","nir_max","known_as","kind","clothing","fading","surface","light","true_area","pid","pv"]].rename(columns=dict(idx="index",n="spots",kind="control_kind",clothing="control_clothing",fading="control_fading",surface="control_surface",light="control_light",true_area="control_area",pid="control_id",pv="control_v")); k["E"]=k.E.round(2); k["N"]=k.N.round(2); k["area"]=k.area.round(2); k["nir_max"]=k.nir_max.round(3); k.to_csv(SC+"key_private.csv",index=False); print("things",len(Q),"controls",len(C),"sheets",F.sheet.max()+1,"zones",Q.zone.value_counts().to_dict(),"known",(Q.known_as!="").sum()); return X,A,M,c
if __name__=="__main__": main(len(sys.argv)>1 and sys.argv[1]=="write")
