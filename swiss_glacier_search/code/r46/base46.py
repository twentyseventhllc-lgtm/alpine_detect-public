"""base46.py: common parts of the ranking (2024, 2026, usable for any year searched with softscan + colscan): reading the tables, zones, joining spots to things, neighbours, cross-checked scores.
Zones: A = today's ice (map 2016-2020), B = up to 60 m beside it; everything else is dropped."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
import sys,time,json,glob; S="/data/glacier_work"; R46=S+"/search/r46/"; W=R46+"work/"; OUT=S+"/search/score/colour/out/"
OUTD=os.path.join(os.environ.get("R46_OUT",R46),""); FINAL=os.environ.get("R46_FINAL",W+"final.pkl" if OUTD==R46 else OUTD+"final_private.pkl")          # another folder for sheets, zoom files and key: set R46_OUT
sys.path[:0]=[R46,S+"/search/score/rank",S+"/search/score/colour",S+"/search/soft",S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd; from scipy.spatial import cKDTree; from icenow import on; from things import join; from m1fold import fold
IRC="E N area length width nir_r top share NIR R G B bgq ground nirabs pas z".split()
CC="E N area length width z s hue net R G B bright own_r own_g own_b noise clut NIR n15 ncell opp ownc".split()
def num(D,cols):
    for c in cols: D[c]=pd.to_numeric(D[c],errors="coerce").astype("float64" if c in("E","N") else "float32")
    return D
def read_ir(tag,keep_all=False):
    """infrared spots of a run (also while it is still running) in zones A and B; black cut-off spots (R and G below .1) dropped"""
    D=num(pd.read_csv(OUT+tag+"_ir.csv",on_bad_lines="skip",low_memory=False),IRC).dropna(subset=["E","N","NIR","R","G","z"]); D=D[D.flight.astype(str).str.len()>15]
    b=on(D.E.values,D.N.values,6); D=D[b&(D[["R","G"]].max(axis=1).values>=.1)].drop_duplicates(["E","N","flight"]).reset_index(drop=True); D["A"]=on(D.E.values,D.N.values,0); D["low5"]=D.low5.astype(str).eq("True")
    for c in ("NIR","R","G","B"): D[c]=D[c].clip(0,30)
    return derive(D)
def derive(D):
    m=lambda a: np.maximum(a.astype("float32"),.02)
    D["fill"]=(D.area/(D.length*D.width)).clip(0,1.5).astype("float32"); D["vis"]=(D.R+D.G)/2; D["nr"]=D.NIR/m(D.R); D["gr"]=D.G/m(D.R); D["br"]=D.B/m(D.R); D["nv"]=D.NIR/m(D.vis); D["qabs"]=D.nir_r*D.bgq; D["qtop"]=D.top*D.bgq; return D
def read_col(tag,weak=False):
    D=pd.read_csv(OUT+tag+("_colour_weak.csv" if weak else "_colour.csv"),on_bad_lines="skip",low_memory=False); D=num(D,CC).dropna(subset=["E","N","s","z"]); D=D[on(D.E.values,D.N.values,6)].drop_duplicates(["E","N","flight"]).reset_index(drop=True); D["A"]=on(D.E.values,D.N.values,0); return dercol(D)
def dercol(D):
    h=np.radians(D.hue.astype(float)); D["hc"]=np.cos(h); D["hs"]=np.sin(h); D["fill"]=(D.area/(D.length*D.width)).clip(0,1.5); D["w"]=D.s*np.sqrt(D.area); D["n15c"]=np.maximum(D.n15-6,0); D["ncc"]=np.maximum(D.ncell-12,0); return D
# ---------------------------------------------------------------- scores from models that have not seen the place
SF="area length width fill nir_r top share NIR R G B bgq pas z low5 nr gr br nv qabs qtop vis".split()
def cv(P,N,F,seeds=(0,1),iters=120,lr=.08,leaves=10,msl=25,wpos=.2,nmax=60000,use=None,maxf=1.,log=None,keep=None):
    """P = painted rows, N = real rows (both with E, N): 5 parts by place (2 km blocks), every row is scored by models that saw neither it nor its place. use = real rows that may serve as examples of false alarms (known people and gear are left out)"""
    from sklearn.ensemble import HistGradientBoostingClassifier as H
    XP=P[F].astype("float32").values; XN=N[F].astype("float32").values; sp=np.zeros(len(P)); sn=np.zeros(len(N)); use=np.ones(len(N),bool) if use is None else np.asarray(use); E=np.r_[P.E.values,N.E.values]; Q=np.r_[P.N.values,N.N.values]
    for s in seeds:
        f=fold(E,Q,s); fp,fn=f[:len(P)],f[len(P):]; r=np.random.RandomState(s)
        for q in range(5):
            i=np.nonzero((fn!=q)&use)[0]; i=r.permutation(i)[:nmax]; j=np.nonzero(fp!=q)[0]; X=np.vstack([XP[j],XN[i]]); y=np.r_[np.ones(len(j)),np.zeros(len(i))]; w=np.where(y==1,len(i)/max(len(j),1)*wpos,1.)
            c=H(max_iter=iters,learning_rate=lr,max_leaf_nodes=leaves,l2_regularization=5.,min_samples_leaf=msl,max_features=maxf,random_state=s,early_stopping=False).fit(X,y,sample_weight=w)
            if (fp==q).any(): sp[fp==q]+=c.decision_function(XP[fp==q])/len(seeds)
            if (fn==q).any(): sn[fn==q]+=c.decision_function(XN[fn==q])/len(seeds)
            if keep is not None: keep.append((s,q,c))
        if log: print(log,"seed",s,round(time.time()-log_t0,1),"s",flush=True)
    return sp,sn
log_t0=time.time()
# ---------------------------------------------------------------- things
GOOD=2.                                                           # spots of a thing that count: at most this much below the best one
def things(D,s0,g,F=SF+["ground","nirabs"]):
    """one line per thing: the values of its best spot (highest first score s0) and sums over the spots that are nearly as good. E,N = place of the best spot"""
    s0=np.asarray(s0,float); g=np.asarray(g); o=np.lexsort((-s0,g)); gs=g[o]; st=np.r_[0,np.nonzero(np.diff(gs))[0]+1]; ng=len(st); size=np.diff(np.r_[st,len(o)]); m=o[st]; T=D.iloc[m][["E","N","flight","A"]+F].reset_index(drop=True).copy(); T["main"]=m; T["s0"]=s0[m]; T["n"]=size
    best=np.repeat(s0[m],size); ok=(s0[o]>=best-GOOD); a=D.area.values[o]*ok; red=lambda f,x: f.reduceat(x,st)
    T["ng"]=red(np.add,ok.astype(int)); T["ag"]=red(np.add,a); T["amax"]=red(np.maximum,a); T["lmax"]=red(np.maximum,D.length.values[o]*ok); T["nir_max"]=red(np.maximum,D.nir_r.values[o]*ok); T["zmax"]=red(np.maximum,D.z.values[o]*ok)
    sec=s0[o].copy(); sec[st]=-99; T["s0b"]=np.maximum(red(np.maximum,sec),-8.); x=D.E.values[o]; y=D.N.values[o]; big=1e9; T["span"]=np.hypot(red(np.maximum,np.where(ok,x,-big))-red(np.minimum,np.where(ok,x,big)),red(np.maximum,np.where(ok,y,-big))-red(np.minimum,np.where(ok,y,big))); return T
def crowd(T,X,s0,size=None):
    """others around a thing: all spots within 15 m and 40 m, and spots within 40 m that score at least as high (minus .5) as the thing; its own spots are not counted"""
    P=T[["E","N"]].values; K=cKDTree(X); n=T.n.values if size is None else size; T["n15"]=np.maximum(K.query_ball_point(P,15.,return_length=True)-n,0); T["n40"]=np.maximum(K.query_ball_point(P,40.,return_length=True)-n,0); lv=np.floor((T.s0.values-.5)*4)/4; al=np.zeros(len(T)); s0=np.asarray(s0,float)
    for l in np.unique(lv): i=np.nonzero(lv==l)[0]; k=s0>=l; al[i]=cKDTree(X[k]).query_ball_point(P[i],40.,return_length=True) if k.any() else 0
    T["al_all"]=al; return T
def cap(T):
    """neighbours count only above a dozen or so (6 within 15 m), so that a party or scattered remains are not punished"""
    T["alike"]=np.maximum(T.al_all-T.ng,0); T["c15"]=np.maximum(T.n15-6,0); T["c40"]=np.maximum(T.n40-12,0); T["cal"]=np.maximum(T.alike-12,0); return T
TF=SF+["s0","ng","ag","amax","lmax","nir_max","zmax","s0b","span","c15","c40","cal"]
