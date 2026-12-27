"""mkcompact.py SET TOP CONTROLS tag=TAG [years=..] [seed=..] [all=CTRLSET] : compact review pages for ONE quick reader: 108 things per page (9 x 12), each 5 m (natural, colour a little stronger) | 16 m natural, hidden painted tests mixed in.
 -> pagesc_TAG/p_NN.jpg, keyc_TAG.csv (private: look at it only after the marks are written down), pagesc_TAG/data.db. things: model/out/SET_YEAR.csv, tests: ctrl_SET.csv/.db"""
import sys,os,json,sqlite3,numpy as np,pandas as pd,cv2
S="/data/glacier_work"; P=S+"/search/net/passes/"; O=S+"/search/net/model/out/"; o=dict(a.split("=",1) for a in sys.argv[1:] if "=" in a); a_=[a for a in sys.argv[1:] if "=" not in a]; s,top,nc=a_[0],int(a_[1]),int(a_[2]); TAG=o.get("tag",s); seed=int(o.get("seed",11)); cs=o.get("ctrl",s)
YR=[int(y) for y in o["years"].split(",")] if "years" in o else list(range(2017,2027)); L=json.load(open(S+"/search/net/model/limits.json")); T=[]
for y in YR:
    f=f"{O}{s}_{y}.csv"
    if os.path.exists(f): q=pd.read_csv(f); q["year"]=y; q["db"]=f"{O}{s}_{y}.crops.db"; q["rel"]=q.score-L.get(str(y),L["all"])["r10"]; T.append(q)
T=pd.concat(T,ignore_index=True).sort_values("rel",ascending=False); n0=len(T); keep=[]; seen={}
for r in T.itertuples():
    k=(int(r.E//2),int(r.N//2),r.year); near=[seen[(k[0]+a,k[1]+b,k[2])] for a in (-1,0,1) for b in (-1,0,1) if (k[0]+a,k[1]+b,k[2]) in seen]; ok=all(np.hypot(r.E-e,r.N-n)>1.5 for e,n in near); keep.append(ok)
    if ok: seen[k]=(r.E,r.N)
T=T[keep]; cut=T.rel.iloc[min(top,len(T))-1]; T=T.head(top).assign(control=0)
C=pd.read_csv(f"{P}ctrl_{cs}.csv"); C=C[C.year.isin(YR)].copy(); C["rel"]=C.score-np.array([L.get(str(y),L["all"])["r10"] for y in C.year]); F=C[(C.found==1)&(C.rel>=cut)].copy(); F["E"],F["N"]=F.fE,F.fN; print("things",n0,"without doubles",sum(keep),"shown",len(T),"| tests painted",len(C),"above the cut",len(F))
F=F.sample(n=min(nc,len(F)),random_state=seed).assign(control=1,db=f"{P}ctrl_{cs}.db"); A=pd.concat([T,F],ignore_index=True).sample(frac=1,random_state=seed).reset_index(drop=True); A["i"]=A.index; D=f"{P}pagesc_{TAG}/"; os.makedirs(D,exist_ok=True); [os.remove(D+x) for x in os.listdir(D)]
con={}; out=sqlite3.connect(D+"data.db"); out.execute("create table crops(i int primary key, jpg blob)"); Z=96; TT=[]
for r in A.itertuples():
    c=con.setdefault(r.db,sqlite3.connect(r.db)); q=c.execute("select jpg from crops where k=?",(f"{r.E:.1f}_{r.N:.1f}",)).fetchone()
    if q is None: t=np.full((Z,2*Z,3),60,np.uint8); print("no picture",r.i)
    else:
        out.execute("insert into crops values(?,?)",(int(r.i),q[0])); f=cv2.imdecode(np.frombuffer(q[0],np.uint8),1).astype(np.float32); w=f.reshape(-1,3); w=w[w.max(1)>6]; md=np.maximum(np.median(w,0),1) if len(w) else np.array([100.]*3); l=md.mean(); y=f/l*118*.35+f/md*118*.65; g=y.mean(2,keepdims=True); z=g+(y-g)*1.7
        t=np.hstack([cv2.resize(np.clip(z[55:105,55:105],0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_CUBIC),cv2.resize(np.clip(y,0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_AREA)])
    t[:,Z-1:Z]=0; b=np.full((11,2*Z,3),235,np.uint8); cv2.putText(b,f"{r.i}  {str(r.year)[2:]}",(2,9),0,.33,(0,0,0),1,cv2.LINE_AA); TT.append(cv2.copyMakeBorder(np.vstack([b,t]),0,2,0,4,cv2.BORDER_CONSTANT))
for k in range(0,len(TT),108):
    t=TT[k:k+108]; t+=[np.zeros_like(TT[0])]*((-len(t))%9); im=np.vstack([np.hstack(t[j:j+9]) for j in range(0,len(t),9)]); cv2.imwrite(f"{D}p_{k//108:02d}.jpg",im,[1,90])
out.commit(); A[[c for c in "i control E N score rel year flight extent area kind clothing light".split() if c in A.columns]].to_csv(f"{P}keyc_{TAG}.csv",index=False); print("pages",(len(TT)+107)//108,"entries",len(TT))
