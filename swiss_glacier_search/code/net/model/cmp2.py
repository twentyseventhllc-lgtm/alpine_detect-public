"""cmp2.py FIRST NAME1,NAME2,... [n=140] [lim1=-.8] [what=cells,val,people] [part= parts=] : numbers of several second networks at the same places of the first look FIRST, on test cells, on the painted check (val) and on the real people; -> out/c2_FIRST_<what><part>.npz
cmp2.py table FIRST : shares found at 2, 5, 10, 20, 50 false things per km2 for each network and mixtures"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; ME=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,ME)
def run():
    from look2 import peaks; import look2; from measure import testcells,cellvalid; from runcells import on,maskkm,side; import numpy as np,cv2,pandas as pd,time; S="/data/glacier_work"
    first,names=sys.argv[1],sys.argv[2].split(","); opt=dict(a.split("=",1) for a in sys.argv[3:]); l1=float(opt.get("lim1",-.8)); F=look2.Finder2(f"{ME}/w/{first}.pt"); nets=[look2.Finder2(f"{ME}/w/{x}.pt").net for x in names]; p,w=int(opt.get("part",0)),int(opt.get("parts",1))
    def scores(Q):
        if not Q: return np.zeros((0,1+2*len(nets)))
        Y=F.cut([(int(r)//4,int(c)//4) for r,c,_ in Q]); O=[np.array([q[2] for q in Q])]
        for m in nets:
            a=np.concatenate([F.score(Y[i:i+32],(0,5),m) for i in range(0,len(Q),32)]); b=np.concatenate([F.score(Y[i:i+32],(1,2,3,4,6,7),m) for i in range(0,len(Q),32)]); O+=[a,(a*2+b*6)/8]
        return np.stack(O,1)
    g_=np.random.default_rng(0); a_=g_.uniform(0,2*np.pi,300); d_=200*np.sqrt(g_.uniform(0,1,300)); DY,DX=(d_*np.sin(a_)).astype(int),(d_*np.cos(a_)).astype(int)
    def crowd(Q,P,v,not_=None):
        """for each place: number of other first-look places within 20 m (all; those above 0), per full circle of seen ground; strongest other one. not_ = mask of painted things that do not count"""
        if not Q: return np.zeros((0,3))
        A=np.array([q[:3] for q in P]).reshape(-1,3); 
        if not_ is not None and len(A): A=A[~not_[np.minimum(A[:,0].astype(int),v.shape[0]-1),np.minimum(A[:,1].astype(int),v.shape[1]-1)]]
        O=[]
        for q in Q:
            y,x=int(q[0])+DY,int(q[1])+DX; k=(y>=0)&(x>=0)&(y<v.shape[0])&(x<v.shape[1]); f=max(v[y[k],x[k]].sum()/300.,.1); d=np.hypot(A[:,0]-q[0],A[:,1]-q[1]); n=(d<200)&(d>20); O.append((n.sum()/f,(n&(A[:,2]>0)).sum()/f,A[n,2].max() if n.any() else -3.))
        return np.array(O)
    for what in opt.get("what","cells,val,people").split(","):
        t0=time.time(); R=[]; K=[]
        if what=="cells":
            X=testcells(int(opt.get("n",140))).iloc[p::w]
            for r in X.itertuples():
                img=cv2.imread(f"{ME}/cells/{r.year}_{r.E}_{r.N}.jpg")
                if img is None: continue
                img=img[...,::-1].copy(); v=cellvalid(img,r.valid); K.append((r.year,maskkm(r.E,r.N,v))); P=peaks(F.heat(img,v),l1,most=400); Q=[q for q in P[:64] if 60<=q[0]<2060 and 60<=q[1]<2060 and on(r.E-6+q[1]*.1,r.N+206-q[0]*.1)]; s=scores(Q); R+=[(r.year,r.E,r.N,q[0],q[1],*u,*t) for q,t,u in zip(Q,s,crowd(Q,P,v))]
        else:
            if what=="val": V=np.load(ME+"/out/valj.npz",allow_pickle=True); T=pd.read_csv(ME+"/out/val.csv"); G=T.groupby("w")
            else: T=pd.read_csv(S+"/search/net/data/people_plain.csv"); G=T.groupby("window")
            for j,(x,g) in enumerate(G):
                if j%w!=p: continue
                if what=="val": a=cv2.imdecode(V["X"][x],1)[...,::-1].copy(); l=cv2.resize(V["L"][x],(640,640),interpolation=cv2.INTER_NEAREST); M=[(i,cv2.dilate((l==r.j).astype(np.uint8),np.ones((11,11),np.uint8))>0) for i,r in zip(g.index,g.itertuples())]; v=np.ones(a.shape[:2],bool)
                else:
                    a=cv2.imread(f"{S}/search/net/data/real/{x}.png")
                    if a is None: continue
                    a=a[...,::-1].copy(); v=cellvalid(a,.5); M=[]
                    for i,r in zip(g.index,g.itertuples()): m=np.zeros(a.shape[:2],np.uint8); cv2.circle(m,(int(round(r.x)),int(round(r.y))),10,1,-1); M.append((i,m>0))
                P=peaks(F.heat(a,v),l1,most=4000); Q=[]; I=[]; no=np.any([m for _,m in M],0) if what=="people" else cv2.dilate((l>0).astype(np.uint8),np.ones((11,11),np.uint8))>0
                for i,m in M: q=[q for q in P if m[min(int(q[0]),m.shape[0]-1),min(int(q[1]),m.shape[1]-1)]]; Q+=q; I+=[i]*len(q); K.append(i)
                R+=[(i,*u,*t) for i,t,u in zip(I,scores(Q),crowd(Q,P,v,no))]
        np.savez(f"{ME}/out/c2_{first}_{what}{p}.npz",R=np.array(R,float),K=np.array(K,float),names=np.array(names)); print(what,len(K),"cells or things",len(R),"places",round(time.time()-t0),"s",flush=True)
def table(first):
    import numpy as np,pandas as pd,glob; L=lambda what: [np.load(f) for f in sorted(glob.glob(f"{ME}/out/c2_{first}_{what}[0-9].npz"))]; D={k:L(k) for k in("cells","val","people")}; names=list(D["cells"][0]["names"]); C=np.concatenate([d["R"] for d in D["cells"]]); km=np.concatenate([d["K"] for d in D["cells"]])[:,1].sum(); S="/data/glacier_work"; from split import side
    T={"val":pd.read_csv(ME+"/out/val.csv"),"people":pd.read_csv(S+"/search/net/data/people_plain.csv")}; T["people"]["side"]=[side(e-.1,n-.1,.2) for e,n in zip(T["people"].E,T["people"].N)]
    c=lambda R,i: R[:,-(1+2*len(names)):][:,i]; W=[("first look",lambda R:c(R,0))]+[(f"{n} 2 pos",lambda R,i=i:c(R,1+2*i)) for i,n in enumerate(names)]+[(f"{n} 8 pos",lambda R,i=i:c(R,2+2*i)) for i,n in enumerate(names)]
    n20=lambda R: R[:,-(1+2*len(names))-3]; n0=lambda R: R[:,-(1+2*len(names))-2]; m20=lambda R: R[:,-(1+2*len(names))-1]; j=2*len(names)
    W+=[(f"{names[-1]} 8 pos - {a} log crowd",lambda R,a=a:c(R,j)-a*np.log1p(n20(R))) for a in(.1,.2,.4)]+[(f"{names[-1]} 8 pos - {a} log strong",lambda R,a=a:c(R,j)-a*np.log1p(n0(R))) for a in(.1,.2,.4)]+[(f"{names[-1]} 8 pos - {a} next one",lambda R,a=a:c(R,j)-a*np.maximum(m20(R),-1)) for a in(.1,.2,.4)]
    if len(names)>1: W+=[(f"{names[0]} {1-a:.1f} + {names[1]} {a:.1f}",lambda R,a=a:(1-a)*c(R,2)+a*c(R,4)) for a in(.3,.5,.7)]+[("mean of all, 8 pos",lambda R:np.mean([c(R,2+2*i) for i in range(len(names))],0)),("all + first look .2",lambda R:.8*np.mean([c(R,2+2*i) for i in range(len(names))],0)+.2*c(R,0))]
    print(f"{km:.2f} km2 of test cells; share found at 2/5/10/20/50 false things per km2")
    for nm,f in W:
        z=np.sort(f(C))[::-1]; lim=[z[min(len(z)-1,max(0,int(round(k*km))-1))] for k in(2,5,10,20,50)]; o=f"{nm:26s}"
        for what in ("val","people"):
            K=np.concatenate([d["K"] for d in D[what]]).astype(int); R=np.concatenate([d["R"] for d in D[what]]); s=pd.Series(f(R)).groupby(R[:,0].astype(int)).max(); t=T[what].loc[K].copy(); t["s"]=s.reindex(K).fillna(-99).values
            if what=="people": t=t[(t.side=="test")&(t.kind=="person")]; g=[("test people",t),("fair",t[t.fair.astype(str).str.lower().isin(["true","1","yes","fair"])])]
            else: g=[("painted",t)]+[(k,t[t.kind==k]) for k in ("whole","half","bundle","torn")]
            for k,q in g: o+=f" | {k} {len(q)}: "+"/".join(f"{100*(q.s>=l).mean():.0f}" for l in lim)
        print(o)
if __name__=="__main__": table(sys.argv[2]) if sys.argv[1]=="table" else run()
