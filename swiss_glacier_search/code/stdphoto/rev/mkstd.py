"""mkstd.py TAG A B NTEST [seed=..] [box=E0,N0,E1,N1] [not=E0,N0,E1,N1] [min=.46]: compact review pages of the 25 cm search: lines A to B (exclusive) of out/std25.csv above the review limit, hidden painted remains mixed in (108 things per page: 5 m stronger colours | 16 m natural).
 -> pages_TAG/p_NN.jpg, pages_TAG/data.db, key_TAG.csv (PRIVATE: look only after the marks are written down)"""
import sys,os,json,sqlite3,glob,numpy as np,pandas as pd,cv2
ST="/data/glacier_work/search/stdphoto/"; P=ST+"rev/"; o=dict(a.split("=",1) for a in sys.argv[1:] if "=" in a); a_=[a for a in sys.argv[1:] if "=" not in a]; TAG,A0,B0,NT=a_[0],int(a_[1]),int(a_[2]),int(a_[3]); seed=int(o.get("seed",3)); mn=float(o.get("min",.46))
T=pd.read_csv(ST+"out/std25.csv"); T["line"]=T.index; n0=len(T); T=T.iloc[A0:B0]; T=T[T.score>=mn]
ins=lambda t,s:(lambda b:(t.E>=b[0])&(t.N>=b[1])&(t.E<b[2])&(t.N<b[3]))([float(v) for v in s.split(",")])
if "box" in o: T=T[ins(T,o["box"])]
if "not" in o: T=T[~ins(T,o["not"])]
T=T.sort_values("score",ascending=False); keep=[]; seen=[]
for r in T.itertuples():                                                  # the same thing twice (border of two cells)
    ok=all((r.E-e)**2+(r.N-n)**2>1.2**2 for e,n in seen[-400:]); keep.append(ok); seen.append((r.E,r.N)) if ok else None
T=T[keep].assign(control=0); W=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(ST+"out/w_std25_a_test25_?.csv"))],ignore_index=True)
W=W[(W.what=="remains")&(W.s>=mn)]; used=set()
for f in glob.glob(P+"key_*.csv"):
    if os.path.basename(f)!=f"key_{TAG}.csv": q=pd.read_csv(f); used|=set(map(tuple,q[q.control==1][["win","wn"]].dropna().values.tolist()))
W=W[[(a,b) not in used for a,b in zip(W.id,W.n.astype(float))]]; W=W.sample(n=min(NT,len(W)),random_state=seed); rng=np.random.default_rng(seed); C=[]; pic={}
for r in W.itertuples():
    im=cv2.imread(f"{ST}test25/{r.id}.png"); y,x=int(r.row+rng.integers(-3,4)),int(r.col+rng.integers(-3,4)); q=cv2.copyMakeBorder(im[...,:3],80,80,80,80,cv2.BORDER_CONSTANT)[y:y+160,x:x+160]; b=cv2.imencode(".jpg",q,[cv2.IMWRITE_JPEG_QUALITY,95,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])[1].tobytes(); k=f"t{r.id}_{r.n}"; pic[k]=b
    C.append(dict(control=1,win=r.id,wn=r.n,score=round(r.s,2),photo=r.year25,kind=r.kind,clothing=r.clothing,light=r.light,cover=r.cover,area=r.area,extent=r.extent,k=k))
A=pd.concat([T,pd.DataFrame(C)],ignore_index=True).sample(frac=1,random_state=seed).reset_index(drop=True); A["i"]=A.index; D=f"{P}pages_{TAG}/"; os.makedirs(D,exist_ok=True); [os.remove(D+x) for x in os.listdir(D)]
c=sqlite3.connect(f"file:{ST}out/std25.crops.db?mode=ro",uri=True,timeout=60); out=sqlite3.connect(D+"data.db"); out.execute("create table crops(i int primary key, jpg blob)"); Z=96; TT=[]
for r in A.itertuples():
    if r.control: b=pic[r.k]
    else: q=c.execute("select jpg from crops where k=?",(f"{r.E:.1f}_{r.N:.1f}",)).fetchone(); b=q[0] if q else None
    if b is None: t=np.full((Z,2*Z,3),60,np.uint8); print("no picture",r.i)
    else:
        out.execute("insert into crops values(?,?)",(int(r.i),b)); f=cv2.imdecode(np.frombuffer(b,np.uint8),1).astype(np.float32); w=f.reshape(-1,3); w=w[w.max(1)>6]; md=np.maximum(np.median(w,0),1) if len(w) else np.array([100.]*3); l=md.mean(); y=f/l*118*.35+f/md*118*.65; g=y.mean(2,keepdims=True); z=g+(y-g)*1.7
        t=np.hstack([cv2.resize(np.clip(z[55:105,55:105],0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_CUBIC),cv2.resize(np.clip(y,0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_AREA)])
    t[:,Z-1:Z]=0; b_=np.full((11,2*Z,3),235,np.uint8); cv2.putText(b_,f"{r.i}",(2,9),0,.33,(0,0,0),1,cv2.LINE_AA); TT.append(cv2.copyMakeBorder(np.vstack([b_,t]),0,2,0,4,cv2.BORDER_CONSTANT))
for k in range(0,len(TT),108):
    t=TT[k:k+108]; t+=[np.zeros_like(TT[0])]*((-len(t))%9); im=np.vstack([np.hstack(t[j:j+9]) for j in range(0,len(t),9)]); cv2.imwrite(f"{D}p_{k//108:02d}.jpg",im,[1,90])
out.commit(); A[[c_ for c_ in "i control E N score photo extent area colour bright ground n15 line win wn kind clothing light cover".split() if c_ in A.columns]].to_csv(f"{P}key_{TAG}.csv",index=False); print("lines in the list",n0,"shown",len(T),"tests",len(C),"pages",(len(TT)+107)//108)
