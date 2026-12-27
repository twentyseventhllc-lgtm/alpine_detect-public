"""make.py SET TAG PARTS NTEST SEED: list for the strict check: real flags of the review (nl_TAG.csv + alone_TAG.csv) + NTEST hidden test bodies, cut into PARTS by area, strongest reviewer confidence first
 -> TAG_1/ .. list.csv (what the checkers see) and key_strict_TAG.csv (private), painted pieces of the tests in patch.pkl (lib.win adds them to the photo of their flight)"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,json,pickle; S="/data/glacier_work"; P=S+"/search/net/passes/"; H=S+"/search/net/strict/"; sys.path[:0]=[H,S+"/search/net/model",S+"/search",S+"/search/net/paint"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd,cv2,fastread; import paintnet as PN; from runcells import on; import lib
s,tag,parts,nt,seed=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]),int(sys.argv[5]); cseed=1; R=pd.concat([pd.read_csv(P+f"nl_{tag}.csv"),pd.read_csv(P+f"alone_{tag}.csv")],ignore_index=True).drop_duplicates(["page","index"]); R=R.assign(test=0)
A=pd.read_csv(P+"all.csv"); n0=int(sys.argv[6]) if len(sys.argv)>6 else None; C=pd.read_csv(P+f"ctrl_{s}.csv"); M=pd.read_csv(P+f"merged_{tag}.csv"); M=M[M.control==1]; print("real",len(R),"tests shown",len(M)); rng=np.random.default_rng(seed)
A=A[(A.set==s)&(A.cover>.5)].sample(n=n0 or 600,weights="ice",random_state=cseed,replace=False).reset_index(drop=True); kc=[(a,b) for a in PN.REMAINS for b in PN.CLOTHES]; OV=pickle.load(open(H+"patch.pkl","rb")) if os.path.exists(H+"patch.pkl") else {}; X=[]
for m in M.sample(frac=1,random_state=seed).itertuples():
    if len(X)>=nt: break
    c=C[(C.fE.round(1)==round(m.E,1))&(C.fN.round(1)==round(m.N,1))]
    if not len(c): continue
    c=c.iloc[0]; i=int(c.i); r=A.iloc[i]
    if r.flight!=c.flight or r.E!=c.cE or r.N!=c.cN: print("order differs",i); break
    same=[k for k in lib.flights(m.E,m.N,int(c.flight[4:8]),int(c.flight[4:8])) if k["day"]==c.flight[4:14] and k["id"]!=c.flight]; ok=True
    for k in same:
        try: q=lib.win(k["id"],"nrgb" if k["nrgb"] and k["day"][:4]>="2024" else "rgb",m.E,m.N,4.)
        except Exception: continue
        if q is not None and q["valid"].mean()>.3: ok=False
    if not ok: continue                       # a second photo of the same day would show the ground without the test
    rg=np.random.default_rng([cseed,i]); spot=None
    for _ in range(40):
        E,N=r.E+rg.uniform(10,190),r.N+rg.uniform(10,190)
        if on(E,N): spot=(round(E),round(N)); break
    E,N=spot; d=fastread.read(lib.B[r.flight]["rgb"],E-24,N-24,E+24,N+24,conns=3); a,res=d["img"][...,:3],d["res"]
    if abs(res/.1-1)>.02: continue
    a=np.ascontiguousarray(a); h,w=a.shape[:2]; q0,q1=max(0,h//2-130),max(0,w//2-130); sub=a[q0:q0+260,q1:q1+260].copy(); E0,N1=float(d["E0"]),float(d["N1"]); k=kc[(i*5+i//28)%28]
    new,th,lb=PN.paint_window(sub,dict(flight=r.flight,E0=E0+q1*.1,N1=N1-q0*.1,res=.1),rg,kinds=[k],n_harmless=0); D=new.astype(np.int16)-sub.astype(np.int16); yy,xx=np.nonzero(np.abs(D).max(2)>0)
    if not len(yy) or not th or (th[0]["kind"],th[0]["clothing"])!=(c.kind,c.clothing): print("differs",i,k,c.kind,c.clothing); continue
    y0,y1,x0,x1=yy.min(),yy.max()+1,xx.min(),xx.max()+1; ty,tx=np.nonzero(lb==1); e,n=E0+(tx.mean()+q1+.5)*.1,N1-(ty.mean()+q0+.5)*.1; print(i,c.kind,c.clothing,c.light,"moved",round(float(np.hypot(e-c.E,n-c.N)),2),D.shape,"patch",y1-y0,x1-x0)
    OV.setdefault(r.flight,[]).append(dict(E0=E0+(q1+x0)*.1,N1=N1-(q0+y0)*.1,res=.1,D=D[y0:y1,x0:x1])); X.append(dict(page=m.page,index=m.index,E=m.E,N=m.N,year=m.year,flight=m.flight,area=m.area,rkind=m.rkind if isinstance(m.rkind,str) else "unclear",confidence=m.confidence if m.confidence==m.confidence else .2,why=m.why if isinstance(m.why,str) else "small thing, colour differs from the ground",test=1,kind=c.kind,clothing=c.clothing,light=c.light))
pickle.dump(OV,open(H+"patch.pkl","wb")); X=pd.DataFrame(X); print("tests taken",len(X)); Q=pd.concat([R,X],ignore_index=True); Q=Q.sort_values(["E"]).reset_index(drop=True); cut=np.array_split(np.arange(len(Q)),parts); KEY=[]
for p,ix in enumerate(cut,1):
    q=Q.iloc[ix].sort_values("confidence",ascending=False).reset_index(drop=True); q["k"]=q.index; os.makedirs(f"{H}{tag}_{p}/z",exist_ok=True); L=q[["k","E","N","year","flight","rkind","confidence","why"]].rename(columns=dict(rkind="reviewer_word",confidence="reviewer_confidence",why="reviewer_reason")); L["E"]=L.E.round(1); L["N"]=L.N.round(1); L.to_csv(f"{H}{tag}_{p}/list.csv",index=False); q["part"]=p; KEY.append(q); print("part",p,len(q),"tests",int(q.test.sum()),"E",round(q.E.min()),"-",round(q.E.max()))
pd.concat(KEY)[["part","k","test","page","index","E","N","flight","kind","clothing","light","rkind","confidence"]].to_csv(H+f"key_strict_{tag}.csv",index=False)
