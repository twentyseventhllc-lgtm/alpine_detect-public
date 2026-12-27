"""measure.py NAME PART [key=value ...]: measures a version of the network on places never used in training. Parts:
 cells [n=480] [part=0/1] : false things on whole cells of the test blocks -> out/m_NAME_cells*.csv (all places with their number) and .km.csv
 windows WHICH            : painted or real windows: painted = S/search/net/paint/test_painted.csv, val = own check, r24p = common final test set, people = S/search/net/data/people_plain.csv, known = known.csv -> out/m_NAME_WHICH.csv with the number at each thing
 table                    : limits and shares found"""
import os; os.environ["OMP_NUM_THREADS"]="1"
from second import *; import pandas as pd,time; from runcells import on,maskkm,side; S="/data/glacier_work"
def cellvalid(img,share):
    if share>=.999: return np.ones(img.shape[:2],bool)
    v=cv2.erode((img.max(2)>12).astype(np.uint8),np.ones((3,3),np.uint8)); return cv2.morphologyEx(v,cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))>0
def testcells(n,extra=False):
    X=pd.read_csv(ME+"/cells/index.csv").drop_duplicates(["year","E","N"]); X=X[[side(a,b)=="test" for a,b in zip(X.E,X.N)]]; X=X[X.valid>.02].sample(frac=1,random_state=5); X["k"]=X.groupby("year").cumcount(); return X.sort_values(["k","year"])[:n].reset_index(drop=True)
def cells(name,opt):
    F=open_net(f"{ME}/w/{name}.pt"); X=testcells(int(opt.get("n",480))); p,w=int(opt.get("part",0)),int(opt.get("parts",1)); X=X.iloc[p::w]; out=f"{ME}/out/m_{name}_cells{p}"; A=[]; C=[]; t0=time.time(); lim=float(opt.get("seconds",3000)); cpu=time.process_time()
    def save(): pd.DataFrame(A,columns="year,cE,cN,row,col,E,N,z,z1,on".split(",")).to_csv(out+".csv",index=False); pd.DataFrame(C,columns="year,cE,cN,flight,km2".split(",")).to_csv(out+".km.csv",index=False)
    for i,r in enumerate(X.itertuples()):
        if time.time()-t0>lim: print("time limit"); break
        img=cv2.imread(f"{ME}/cells/{r.year}_{r.E}_{r.N}.jpg")
        if img is None: continue
        img=img[...,::-1].copy(); v=cellvalid(img,r.valid); C.append((r.year,r.E,r.N,r.flight,round(maskkm(r.E,r.N,v),5)))
        for a,b,z,z1 in find(F,img,v):
            if 60<=a<2060 and 60<=b<2060: E,N=r.E-6+b*.1,r.N+206-a*.1; A.append((r.year,r.E,r.N,round(a),round(b),round(E,1),round(N,1),round(z,3),round(z1,3),int(on(E,N))))
        if i%40==39: save(); print(i+1,"cells",round(time.time()-t0),"s",round((time.process_time()-cpu)/(i+1),2),"s processor time per cell",flush=True)
    save(); print("END",len(C),"cells",round(sum(c[4] for c in C),2),"km2",round(time.time()-t0),"s",flush=True)
def near(P,r,c,d): return max([z for a,b,z,_ in P if (a-r)**2+(b-c)**2<=d*d],default=-99.)
def nearmask(P,m,r=5):
    """strongest place on the thing (mask in pixels, grown by r pixels)"""
    if not m.any(): return -99.,-99.
    k=cv2.dilate(m.astype(np.uint8),np.ones((2*r+1,)*2,np.uint8))>0; q=[(z,z1) for a,b,z,z1 in P if k[min(int(a),k.shape[0]-1),min(int(b),k.shape[1]-1)]]; return max(q,default=(-99.,-99.))
def windows(name,which,opt):
    F=open_net(f"{ME}/w/{name}.pt"); R=[]; t0=time.time(); most=int(opt.get("most",40)); FF=lambda a,v=None,k=None: find(F,a,np.ones(a.shape[:2],bool) if v is None else v,-6.,most,k)
    if which=="val":
        V=np.load(ME+"/out/valj.npz",allow_pickle=True); T=pd.read_csv(ME+"/out/val.csv")
        for w,g in T.groupby("w"):
            l=cv2.resize(V["L"][w],(640,640),interpolation=cv2.INTER_NEAREST); P=FF(cv2.imdecode(V["X"][w],1)[...,::-1].copy(),None,(l>0)&(l<255))
            for i,r in zip(g.index,g.itertuples()): R.append((i,*nearmask(P,l==r.j)))
    elif which=="r24p":
        sys.path.insert(0,S+"/search/r46/paint"); import load_painted as LP; T=LP.table(); T=T[T.typ=="24p"].reset_index(drop=True)
        for w,g in T.groupby("id"):
            for i,r in zip(g.index,g.itertuples()):
                d=LP.get(r.id,r.v); m=d["cov"]>.1; v=None if d["valid"].mean()>.999 else cv2.erode(d["valid"].astype(np.uint8),np.ones((3,3),np.uint8))>0; a=nearmask(FF(d["img"].copy(),v,m),m); b=nearmask(FF(d["orig"].copy(),v,m),m); R.append((i,a[0],a[1],b[0]))
    elif which=="painted":
        T=pd.read_csv(S+"/search/net/paint/test_painted.csv"); sys.path.insert(0,S+"/search/net/data"); import load; T=T[T.id.isin(set(T.id.unique()[::int(opt.get("every",1))]))].reset_index(drop=True); k0=opt.get("orig","1")=="1"
        for n_,(w,g) in enumerate(T.groupby("id",sort=False)):
            f=f"{S}/search/net/paint/test_painted/{w}"; a=cv2.imread(f+".png")[...,::-1].copy(); lb=cv2.imread(f+"_label.png",-1); v=a.max(2)>0; P=FF(a,cellvalid(a,.5) if v.mean()<.999 else None,lb>0); P0=[]
            if k0: o=load.get(w)["img"]; P0=FF(o.copy(),cellvalid(o,.5) if v.mean()<.999 else None,lb>0)
            for what,lab in (("remains",1),("harmless",2)):
                q=g[g.what==what]
                if not len(q): continue
                yy,xx=np.nonzero(lb==lab); o_=np.argmin([(yy-r.row)**2+(xx-r.col)**2 for r in q.itertuples()],0) if len(yy) else np.zeros(0,int)
                for j,(i,r) in enumerate(zip(q.index,q.itertuples())): m=np.zeros(lb.shape,bool); m[yy[o_==j],xx[o_==j]]=True; R.append((i,*nearmask(P,m),nearmask(P0,m)[0]))
    elif which=="people":
        T=pd.read_csv(S+"/search/net/data/people_plain.csv"); T["side"]=[side(e-.1,n-.1,.2) for e,n in zip(T.E,T.N)]
        for w,g in T.groupby("window"):
            a=cv2.imread(f"{S}/search/net/data/real/{w}.png")
            if a is None: print("no picture",w); continue
            a=a[...,::-1].copy(); v=cellvalid(a,.5); k=np.zeros(a.shape[:2],np.uint8); [cv2.circle(k,(int(round(r.x)),int(round(r.y))),12,1,-1) for r in g.itertuples()]; P=FF(a,v,k>0)
            for i,r in zip(g.index,g.itertuples()): m=np.zeros(a.shape[:2],np.uint8); cv2.circle(m,(int(round(r.x)),int(round(r.y))),int(opt.get("rad",9)),1,-1); R.append((i,*nearmask(P,m>0,1)))
    elif which=="known":
        T=pd.read_csv(S+"/search/net/data/known.csv")
        for w,g in T.groupby("window"):
            a=cv2.imread(f"{S}/search/net/data/known/{w}.png")
            if a is None: print("no picture",w); continue
            a=a[...,::-1].copy(); P=FF(a,cellvalid(a,.5),None)
            for i,r in zip(g.index,g.itertuples()): m=np.zeros(a.shape[:2],np.uint8); cv2.circle(m,(int(round(r.x)),int(round(r.y))),12,1,-1); q=nearmask(P,m>0,1); R.append((i,*q,float(sum(1 for p in P if p[2]>q[0]))))
    C=["i","s","s1","s0"][:len(R[0])] if R else []; T=T.join(pd.DataFrame(R,columns=C).set_index("i")); T.to_csv(f"{ME}/out/m_{name}_{which}.csv",index=False); print(which,len(R),"things",round(time.time()-t0),"s",flush=True)
def loadcells(name):
    import glob; A=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{ME}/out/m_{name}_cells[0-9].csv"))]); K=pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{ME}/out/m_{name}_cells[0-9].km.csv"))]); A=A[A.on==1]; f=ME+"/real_in_testcells.csv"
    if os.path.exists(f):                                                          # real people, machines and gear in the test cells are no false things
        k=np.zeros(len(A),bool)
        for r in pd.read_csv(f).itertuples(): k|=((A.year==r.year)&(np.hypot(A.E-r.E,A.N-r.N)<r.radius)).values
        if not getattr(loadcells,"said",0): print("places on real people, machines and gear left out of the false things:",int((k&(A.z>-20)).sum())); loadcells.said=1
        A=A[~k]
    return A,K
def show(T,L,by,rates=(2,5,10,20,50)):
    """share found (in %) at the limits L[year][rate]"""
    for b in [b for b in by if b in T]:
        out=[]
        for k,g in T.groupby(b):
            y=g.year.astype(int).values; s=g.s.values; s0=g.s0.values if "s0" in g else np.full(len(g),-99.); out.append(f"{k}({len(g)}): "+"/".join(str(round(100*np.mean([(a>L[q][f])&(o<=L[q][f]) for a,o,q in zip(s,s0,y)]))) for f in rates))
        print(f"  {b}: "+"  ".join(out))
def limits_by_year(A,K,rates=(2,5,10,20,50),shrink=1.):
    """limit for each year: number passed by so many things per km2; the years have few things, therefore moved halfway towards the limit of all years (shrink = km2 weight)"""
    L={}; allr=limits(A.z.values,K.km2.sum(),rates); L["all"]=allr
    for y,k in K.groupby("year"): L[int(y)]=limits(A[A.year==y].z.values,k.km2.sum(),rates)
    return L
def table(name,opt):
    A,K=loadcells(name); L=limits_by_year(A,K); knowntable(name,L["all"]); G={y:L["all"] for y in range(2015,2030)}; print(len(K),"cells",round(K.km2.sum(),2),"km2; limits for 2,5,10,20,50 per km2, all years:",[round(v,2) for v in L["all"].values()])
    for y in sorted(k for k in L if k!="all"): k=K[K.year==y].km2.sum(); a=A[A.year==y].z; print("  ",y,round(k,2),"km2; own limits",[round(v,2) for v in L[y].values()],"; false per km2 at the common limits",[float(round((a>=v).sum()/k,1)) for v in L["all"].values()])
    for w,by in (("val",("kind","clothing","light","year")),("painted",("kind","clothing","light","cover","setting","year")),("r24p",("kind","clothing","light")),("people",("side","fair","position","year","clothing","surface"))):
        f=f"{ME}/out/m_{name}_{w}.csv"
        if not os.path.exists(f): continue
        T=pd.read_csv(f); T["all_"]="ALL"
        if w=="painted":
            H=T[T.what=="harmless"]; T=T[(T.what=="remains")]; print("harmless painted things (test set) passed:"); show(H,G,("all_",)); T["visible"]=pd.cut(T.z.abs(),[-1,.7,1.2,2,3.5,99]).astype(str); by=by+("visible",)
        if w=="people": T["fair"]=T.side+" "+T.fair; T["clothing"]=T.clothing.fillna("-"); T["surface"]=T.surface.fillna("-"); print("people of the training blocks:"); show(T[(T.side=="train")&(T.kind=="person")],G,("all_",)); T=T[(T.side=="test")&(T.kind=="person")]
        print(w,"at the common limits (2/5/10/20/50 per km2)"); show(T,G,("all_",)+by)
        if "light" in T: print("   sunlit only:"); show(T[T.light=="sun"],G,("kind",))
def knowntable(name,L):
    f=f"{ME}/out/m_{name}_known.csv"
    if not os.path.exists(f): return
    T=pd.read_csv(f); print("known things (number; passes the common limit of the smallest of 2, 5, 10, 20, 50 per km2; stronger places in the same 64 m window):")
    for r in T.itertuples(): k=[f for f in (2,5,10,20,50) if r.s>=L[f]]; print(f"   {r.name:20s} {r.filetype:9s} {r.year if 'year' in T else r.flight[4:8]} {r.s:6.2f}  {'within '+str(k[0])+' per km2' if k else 'not found'}  {int(r.s0)}  {r.what}")
if __name__=="__main__":
    name,part=sys.argv[1:3]; opt=dict(a.split("=",1) for a in sys.argv[3:] if "=" in a)
    if part=="cells": cells(name,opt)
    elif part=="windows": [windows(name,w,opt) for w in sys.argv[3].split(",")]
    elif part=="table": table(name,opt)
