"""things.py: joins the spots of the search table to things. Same code for the real table and for the painted windows.
join(E,N,strength,r=3): spots that hang together by steps of at most r; a group that is wider than 2 r is cut into pieces around its strongest spots (every piece at most r from its strongest spot)."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/search/score/rank",S+"/search/score/paint"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd; from scipy.spatial import cKDTree; from scipy.sparse import coo_matrix; from scipy.sparse.csgraph import connected_components
O=S+"/search/score/rank/"; COL="E N area length width nir_r top share NIR R G B bgq flight".split()
def spots():
    D=pd.read_csv(S+"/search/out/nirsweep_2025.csv",low_memory=False)
    for c in COL[:-1]: D[c]=pd.to_numeric(D[c],errors="coerce")
    return D.dropna(subset=["E","N","NIR","R","G"]).drop_duplicates(["E","N","flight"]).reset_index(drop=True)
def join(E,N,w,r=3.):
    X=np.c_[E,N]; n=len(X); T=cKDTree(X); p=T.query_pairs(r,output_type="ndarray"); g=connected_components(coo_matrix((np.ones(len(p)),(p[:,0],p[:,1])),shape=(n,n)),directed=False)[1]
    d=pd.DataFrame(dict(g=g,E=E,N=N)); a=d.groupby("g")[["E","N"]].agg(np.ptp); wide=set(a.index[np.hypot(a.E.E if hasattr(a.E,"E") else a["E"],a["N"])>2*r]) if True else set()
    out=g.astype(np.int64).copy(); nxt=int(g.max())+1; ix=np.nonzero(np.isin(g,list(wide)))[0]
    if len(ix):
        o=ix[np.argsort(-np.asarray(w)[ix],kind="stable")]; free=np.zeros(n,bool); free[ix]=True; nb=dict(zip(ix,T.query_ball_point(X[ix],r)))
        for i in o:
            if not free[i]: continue
            q=[j for j in nb[i] if free[j]]; out[q]=nxt; free[q]=False; nxt+=1
    return np.unique(out,return_inverse=True)[1]
def table(D,g):
    """one line per thing: sums, largest values, means weighted by area"""
    d=D.assign(g=g); a=d.area.values
    for c in ("nir_r","NIR","R","G","B","bgq","share","E","N"): d["w_"+c]=d[c].values*a
    q=d.groupby("g"); A=q.area.sum(); T=pd.DataFrame(dict(n=q.size(),area=A,amax=q.area.max(),lmax=q.length.max(),wmax=q.width.max(),nir_max=q.nir_r.max(),top=q.top.max()))
    for c in ("nir_r","NIR","R","G","B","bgq","share","E","N"): T[{"nir_r":"nir_w"}.get(c,c)]=q["w_"+c].sum()/A
    k=d.sort_values("area",ascending=False,kind="stable").drop_duplicates("g").set_index("g"); T["flight"]=k.flight; T["Eb"]=k.E; T["Nb"]=k.N; T["fill"]=(k.area/(k.length*k.width)).clip(0,1.5); T["span"]=np.hypot(q.E.max()-q.E.min(),q.N.max()-q.N.min()); return T
def near(T,X,g,area,nir):
    """others around a thing: spots of other things within 3-15 m and 15-40 m, and spots at least as strong (half its area, its contrast - .1) within 40 m"""
    K=cKDTree(X); Q=K.query_ball_point(T[["E","N"]].values,40.); n15=np.zeros(len(T)); n40=np.zeros(len(T)); al=np.zeros(len(T)); ids=T.index.values; P=T[["E","N","amax","nir_max"]].values
    for i,z in enumerate(Q):
        z=np.asarray(z,int); z=z[g[z]!=ids[i]] if len(z) else z
        if not len(z): continue
        d=np.hypot(X[z,0]-P[i,0],X[z,1]-P[i,1]); n15[i]=(d<=15).sum(); n40[i]=len(z); al[i]=((area[z]>=.5*P[i,2])&(nir[z]>=P[i,3]-.1)).sum()
    T["n15"]=n15; T["n40"]=n40; T["alike"]=al; return T
def ratios(T):
    T["vis"]=(T.R+T.G)/2; T["nr"]=T.NIR/T.R; T["gr"]=T.G/T.R; T["br"]=T.B/T.R; T["nv"]=T.NIR/T.vis; T["qabs"]=T.nir_w*T.bgq; T["qtop"]=T.top*T.bgq; return T
if __name__=="__main__":
    import time; from icenow import on; t0=time.time(); D=spots(); a=on(D.E,D.N,0); b=on(D.E,D.N,6); print(len(D),"spots; A",int(a.sum()),"B",int((b&~a).sum()),"C",int((~b).sum()),round(time.time()-t0,1),"s",flush=True)
    m=on(D.E,D.N,7); D["ab"]=b; Z=D[m].reset_index(drop=True); g=join(Z.E.values,Z.N.values,Z.area.values*(Z.nir_r.values-1)); print("things within 70 m",g.max()+1,round(time.time()-t0,1),"s",flush=True)
    T=table(Z,g); T["zone"]=np.where(on(T.E,T.N,0),"A",np.where(on(T.E,T.N,6),"B","C")); T=near(T,Z[["E","N"]].values,g,Z.area.values,Z.nir_r.values); T=ratios(T); Z["g"]=g; Z.to_pickle(O+"spots.pkl"); T.to_pickle(O+"things.pkl")
    print("things",T.zone.value_counts().to_dict(),round(time.time()-t0,1),"s"); print(T.groupby("zone").n.describe(percentiles=[.5,.9,.99]).round(1).to_string()); print(T.groupby("zone").span.describe(percentiles=[.5,.9,.99]).round(1).to_string())
