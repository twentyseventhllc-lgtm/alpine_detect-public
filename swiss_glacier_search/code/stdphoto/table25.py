"""table25.py TAG [mode=a] [set=test25] [cells=new|all] [write=FILE.json]: limits for 1, 2, 5, 10 (20, 50) false finds per km2 from the test cells (out/c_TAG_MODE.csv, line fit of the number against the logarithm of the rate) and the share of painted things found at these limits"""
import sys,json,glob,os,numpy as np,pandas as pd; O="/data/glacier_work/search/stdphoto"; RT=(1,2,5,10,20,50)
def cells(tag,mode="a",part="new"):
    A=pd.read_csv(f"{O}/out/c_{tag}_{mode}.csv"); K=pd.read_csv(f"{O}/out/c_{tag}_{mode}.km.csv").drop_duplicates(["E","N","year"])
    if part!="all": A=A[A.part==part]; K=K[K.part==part]
    if os.path.exists(O+"/test_drop.csv"):                                                     # real people, machines, buildings on the test cells (looked at by eye) are no false finds
        d=pd.read_csv(O+"/test_drop.csv"); k=np.zeros(len(A),bool)
        for r in d.itertuples(): k|=(np.hypot(A.x-r.x,A.y-r.y)<r.r).values
        A=A[~k]
    return A.reset_index(drop=True),K
def fit(z,km,lo=1.,hi=60.):
    z=np.sort(z)[::-1]; r=np.arange(1,len(z)+1)/km; k=(r>=lo)&(r<=hi)&(z>-20); x=np.log(r[k]); w=np.sqrt(1/np.maximum(r[k],1e-3)); w/=w.sum(); mx,mz=(w*x).sum(),(w*z[k]).sum(); b=(w*(x-mx)*(z[k]-mz)).sum()/(w*(x-mx)**2).sum(); return lambda q: float(mz+b*(np.log(q)-mx))
def lim(A,K,rates=RT): f=fit(A.z.values,float(K.km2.sum())); return [round(f(r),2) for r in rates]
def share(q,L): return "/".join(f"{100*float(((q.s>=l)&(q.s0<l)).mean()):.0f}" for l in L)
def painted(tag,mode="a",s="test25"):
    f=sorted(glob.glob(f"{O}/out/w_{tag}_{mode}_{s}.csv")+glob.glob(f"{O}/out/w_{tag}_{mode}_{s}_[0-9].csv")); T=pd.concat([pd.read_csv(x) for x in f]).drop_duplicates(["id","n"]); g=f"{O}/ground_{s}.csv"; return T.merge(pd.read_csv(g)[["id","n","ground"]],on=["id","n"],how="left") if os.path.exists(g) else T
if __name__=="__main__":
    tag=sys.argv[1]; opt=dict(a.split("=") for a in sys.argv[2:]); mode=opt.get("mode","a"); s=opt.get("set","test25"); A,K=cells(tag,mode,opt.get("cells","new")); km=K.km2.sum(); L=lim(A,K); print(f"{tag} {mode}: {len(K)} cells, {km:.2f} km2 on ice + 60 m; limits for {RT} per km2: {L}; really counted there: {[round(float((A.z>=l).sum()/km),1) for l in L]}")
    for y,k in K.groupby("year"): a=A[A.year==y]; print("  ",y,len(k),"cells",round(k.km2.sum(),2),"km2; false per km2 at the common limits:",[round(float((a.z>=l).sum()/k.km2.sum()),1) for l in L])
    T=painted(tag,mode,s); r=T[T.what=="remains"]; print(f"painted remains found (set {s}), % at {RT} per km2:  ALL({len(r)}) {share(r,L)}")
    for c in ("kind","clothing","light","ground","year25"):
        if c in r: print("  "+c+":  "+"   ".join(f"{k}({len(g)}) {share(g,L)}" for k,g in r.groupby(c)))
    q=r[r.light=="sun"]; print("  sun only, kind:  "+"   ".join(f"{k}({len(g)}) {share(g,L)}" for k,g in q.groupby("kind"))); print("  sun only, kind and ground:  "+"   ".join(f"{k[0]} {k[1]}({len(g)}) {share(g,L[:4])}" for k,g in q.groupby(["kind","ground"]))); h=T[T.what!="remains"]; print(f"  harmless painted things passed: ({len(h)}) {share(h,L)}")
    if "write" in opt: json.dump(dict(all=dict(zip([f"r{x}" for x in RT],L),low=round(fit(A.z.values,km)(25),2),review=L[2],km2=round(float(km),2),net=tag)),open(O+"/"+opt["write"],"w"),indent=1)
