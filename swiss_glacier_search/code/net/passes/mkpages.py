"""mkpages.py SET TOP CONTROLS [ONLYLOOK=0]: review pages of a pass. Takes the TOP strongest things of all years of the pass (score against the year's 10-per-km2 limit), hides CONTROLS found test bodies among them (their score spread as found), mixes, 18 things a page.
 Tile = natural 5 m | strong colour 5 m (difference from the ground round it x 2.5) | natural 16 m with the 5 m box.  -> pages_SET/page_NNN.jpg, key_SET.csv (private), pages_SET/data.db (raw crops by page and index, for zoomp.py); options years=2020,2021 tag=A1"""
import sys,os,json,sqlite3,numpy as np,pandas as pd,cv2; S="/data/glacier_work"; P=S+"/search/net/passes/"; O=S+"/search/net/model/out/"; _o=dict(a.split("=",1) for a in sys.argv[1:] if "=" in a); sys.argv=[a for a in sys.argv if "=" not in a or a==sys.argv[0]]; s,top,nc=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]); YR=[int(y) for y in _o["years"].split(",")] if "years" in _o else list(range(2018,2027)); TAG=_o.get("tag",s); cv2.setNumThreads(1)
L=json.load(open(S+"/search/net/model/limits.json")); T=[]
for y in YR:
    f=f"{O}{s}_{y}.csv"
    if os.path.exists(f): q=pd.read_csv(f); q["year"]=y; q["db"]=f"{O}{s}_{y}.crops.db"; q["rel"]=q.score-L.get(str(y),L["all"])["r10"]; T.append(q)
T=pd.concat(T); n0=len(T); T=T.sort_values("rel",ascending=False); keep=[]; seen={}
for r in T.itertuples():      # the same thing found twice (neighbouring squares) once only
    k=(int(r.E//2),int(r.N//2)); near=[seen[(k[0]+a,k[1]+b)] for a in (-1,0,1) for b in (-1,0,1) if (k[0]+a,k[1]+b) in seen]; ok=all(np.hypot(r.E-e,r.N-n)>1.5 for e,n in near); keep.append(ok)
    if ok: seen[k]=(r.E,r.N)
T=T[keep]; cut=T.rel.iloc[min(top,len(T))-1]; T=T.head(top).assign(control=0); C=pd.read_csv(f"{P}ctrl_{s}.csv"); C=C[C.year.isin(YR)]; C["rel"]=C.score-np.array([L.get(str(y),L["all"])["r10"] for y in C.year]); print("things",n0,"without doubles",len(keep) and sum(keep),"taken",len(T),"cut at rel",round(cut,2)); F=C[(C.found==1)&(C.rel>=cut)]; g=lambda c: C.assign(ok=(C.found==1)&(C.rel>=cut)).groupby(c).ok.agg(["mean","size"]).round(2)
print("test bodies painted",len(C),"found above the cut",len(F)); print(g(["kind"]).to_string()); print(g(["kind","light"]).to_string()); print(g(["clothing"]).to_string()); F=F.sample(n=min(nc,len(F)),random_state=3).assign(control=1,db=f"{P}ctrl_{s}.db"); F["tE"],F["tN"]=F.E,F.N; F["E"],F["N"]=F.fE,F.fN
A=pd.concat([T,F],ignore_index=True).sample(frac=1,random_state=11).reset_index(drop=True); A["page"]=A.index//18; A["index"]=A.index%18; D=f"{P}pages_{TAG}/"; os.makedirs(D,exist_ok=True); [os.remove(D+x) for x in os.listdir(D) if x.startswith("page_") or x=="data.db"]
con={}; out=sqlite3.connect(D+"data.db"); out.execute("create table crops(page int, idx int, jpg blob)"); Z=230
def crop(r):
    c=con.setdefault(r.db,sqlite3.connect(r.db)); q=c.execute("select jpg from crops where k=?",(f"{r.E:.1f}_{r.N:.1f}",)).fetchone(); return None if q is None else q[0]
def natural(a,z,m=None):
    f=a.astype(np.float32); m=m if m is not None else max(float(np.median(f[f.max(2)>0].mean(1))) if (f.max(2)>0).any() else 100,8.); return np.clip(cv2.resize(f*(122./m),(z,z),interpolation=cv2.INTER_CUBIC),0,255),m
def strong(a,z):
    f=a.astype(np.float32)+4; b=f[45:115,45:115]; w=f.reshape(-1,3); w=w[w.max(1)>6]; g=np.median(w,0) if len(w) else np.array([100.]*3); y=np.log(b/g); l=y.mean(2,keepdims=True); d=y-l; v=np.exp(np.clip(l*1.25,-1.6,1.1)+np.clip(d*2.8,-1.2,1.2))*105; return np.clip(cv2.resize(np.clip(v,0,255),(z,z),interpolation=cv2.INTER_CUBIC),0,255)
miss=0
for p,g_ in A.groupby("page"):
    tiles=[]
    for r in g_.itertuples():
        j=crop(r)
        if j is None: miss+=1; a=np.zeros((160,160,3),np.uint8)
        else: a=cv2.imdecode(np.frombuffer(j,np.uint8),1)[...,::-1]; out.execute("insert into crops values(?,?,?)",(int(p),int(g_.loc[r.Index,"index"]),j))
        n16,m=natural(a,Z); n5,_=natural(a[55:105,55:105],Z,m); s5=strong(a,Z); q=int(Z*5/16); c=(Z-q)//2; n16=n16.astype(np.uint8).copy(); cv2.rectangle(n16,(c,c),(c+q,c+q),(255,255,0),1); n5=n5.astype(np.uint8).copy(); s5=s5.astype(np.uint8).copy()
        # strong view shows 7 m, natural close view 5 m
        for t,w in ((n5,1),(s5,1)):
            for x0,y0,x1,y1 in ((Z//2,0,Z//2,7),(Z//2,Z-7,Z//2,Z),(0,Z//2,7,Z//2),(Z-7,Z//2,Z,Z//2)): cv2.line(t,(x0,y0),(x1,y1),(255,0,255),1)
        h=np.full((18,Z*3+4,3),255,np.uint8); cv2.putText(h,f"{int(g_.loc[r.Index,'index'])}   5 m | strong colour 7 m | 16 m",(3,13),0,.42,(0,0,0),1,cv2.LINE_AA); tiles.append(np.vstack([h,np.hstack([n5,np.zeros((Z,2,3),np.uint8),s5,np.zeros((Z,2,3),np.uint8),n16]),np.full((3,Z*3+4,3),255,np.uint8)]))
    tiles+=[np.full_like(tiles[0],255)]*(18-len(tiles)); pg=np.vstack([np.hstack([np.hstack([tiles[i*3+j],np.full((tiles[0].shape[0],6,3),255,np.uint8)]) for j in range(3)]) for i in range(6)]); cv2.imwrite(f"{D}page_{p:03d}.jpg",cv2.resize(pg,None,fx=.86,fy=.86,interpolation=cv2.INTER_AREA)[...,::-1],[1,88])
out.commit(); cols=[c for c in "page index control E N tE tN score rel year flight extent area kind clothing light".split() if c in A.columns]; A[cols].to_csv(f"{P}key_{TAG}.csv",index=False); print("pages",A.page.max()+1,"things",len(A),"controls",int(A.control.sum()),"crops missing",miss,"page size",pg.shape)
