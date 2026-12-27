"""gapfill.py YEAR TAG [workers] [minutes] [n=60 seed=1] : fills the holes that nirsweep3.py left. nirsweep3 searches every 200 m cell on ONE flight only; where that picture covers only a part of the cell, the rest was never looked at.
Here every cell with less than .0396 km2 in out/TAG_colour.done (or TAG_ir.done) is taken again: all flights of the YEAR (part of the flight name, e.g. 2025) are read one after the other, and only ground that no earlier picture showed is searched (infrared finder when the file has infrared, colour finder always).
ironly=1: only the infrared search (no colour). Writes out/gap_TAG_ir.csv, out/gap_TAG_colour.csv, out/gap_TAG.done (e n km2_first km2_added km2_added_ir flights). Can be stopped and started again."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"); import cv2; cv2.setNumThreads(1)
import sys,time,json; sys.dont_write_bytecode=True; ME=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,ME)
import numpy as np,pandas as pd, nirsweep3 as S3, fastread
from colscan import colscan, judge
S_="/data/glacier_work"; sys.path[:0]=[S_+"/search/soft",S_+"/search/fast"]; from softscan import softscan; from onfast import on; IRONLY=False
def soft(d,b,fid,x0,y0,x1,y1):
    """the softer infrared finder, the same as sweep5.infra, on a part of a cell (27 Dec 2026; before that the older finder nirscan was used here: gapfill_oldrule.py)"""
    if b=="RGBN": d=dict(d,img=d["img"][...,[3,0,1,2]].astype(np.float32)*257.)
    T=softscan(d,x0,y0,x1,y1,fid)
    if len(T): T=T[on(T.E.values.astype(float),T.N.values.astype(float),6)&(T[["R","G"]].astype(float).max(axis=1)>=.1)].reset_index(drop=True)
    if len(T):
        for c in ("nir_r","top","share","NIR","R","G","B","bgq","ground","z"): T[c]=T[c].astype(float).round(3)
        T["nirabs"]=T.nirabs.round(0)
    return T
def grid(d,e,n):
    """which .5 m squares of the cell have a picture"""
    x=((e+.25+.5*np.arange(400)-d["E0"])/d["res"]).astype(int); y=((d["N1"]-(n+.25+.5*np.arange(400)))/d["res"]).astype(int); v=d["valid"]; ok=(x>=0)&(x<v.shape[1]); oy=(y>=0)&(y<v.shape[0]); g=np.zeros((400,400),bool); g[np.ix_(oy,ok)]=v[np.ix_(y[oy],x[ok])]; return g
def keep(T,e,n,new):
    if not len(T): return T
    i=((T.E.to_numpy()-e)/.5).astype(int).clip(0,399); j=((T.N.to_numpy()-n)/.5).astype(int).clip(0,399); inside=(T.E>=e)&(T.E<e+200)&(T.N>=n)&(T.N<n+200); return T[inside.to_numpy()&new[j,i]]
def maskgrid(url,e,n):
    """like grid(), but reads only the small mask of the file; None when the file has no mask"""
    t,p,m,r,X,Y,nd=fastread.page(url)
    if m is None: return None
    c0,c1=int(np.floor((e-X)/r)),int(np.ceil((e+200-X)/r)); r0,r1=int(np.floor((Y-n-200)/r)),int(np.ceil((Y-n)/r)); return grid(dict(valid=fastread.window(url,m,r0,c0,r1-r0,c1-c0,3)[...,0]>0,res=r,E0=X+c0*r,N1=Y-r0*r),e,n)
def work(a):
    (e,n),fl,first,conns=a; t0=time.time(); I=[]; C=[]; used=[]; add=addir=0.; M=15.
    try:
        seen=np.zeros((400,400),bool); seenir=seen.copy(); fk=(first.split(":")[0],"rgb" if first.endswith(":rgb") else "nrgb"); order=[fk]+[f for f in fl if f!=fk]; k0=0.
        for i,(fid,kind) in enumerate(order):
            if seen.all() and seenir.all(): break
            url=S3.K[fid][kind]
            if not url: continue
            g=maskgrid(url,e,n); d=None
            if g is None: d=fastread.read(url,e-M,n-M,e+200+M,n+200+M,conns=conns); g=grid(d,e,n)
            if i==0:
                seen|=g; k0=float(g.mean())*.04
                if kind=="nrgb": seenir|=g
                continue
            b=S3.bands(fid,kind); new=g&~seen; newir=g&~seenir if kind=="nrgb" else np.zeros_like(g); do=[new.mean()>.0025 and not IRONLY,newir.mean()>.0025]
            if any(do):
                w=(new if do[0] else newir)|(newir if do[1] else new); y=np.flatnonzero(w.any(1)); x=np.flatnonzero(w.any(0)); x0,x1,y0,y1=e+x[0]*.5,e+x[-1]*.5+.5,n+y[0]*.5,n+y[-1]*.5+.5                    # only the part of the cell with new ground, with 15 m round it
                if d is None: d=fastread.read(url,x0-M,y0-M,x1+M,y1+M,conns=conns)
                if do[0]:
                    T=colscan(d,b,x0,y0,x1,y1,fid); T=T.assign(file=kind) if len(T) else T; good,weak=judge(T,x0,y0,x1,y1); C.append(keep(good,e,n,new)); add+=float(new.mean())*.04
                if do[1]:
                    I.append(keep(soft(d,b,fid,x0,y0,x1,y1),e,n,newir)); addir+=float(newir.mean())*.04
                used.append(fid[4:]+":"+kind)
            seen|=g
            if kind=="nrgb": seenir|=g
        return e,n,k0,add,addir,used,[pd.concat(x) if any(len(q) for q in x) else pd.DataFrame() for x in (I,C)],None,time.time()-t0
    except Exception as x: return e,n,0.,0.,0.,[],None,f"{type(x).__name__} {x}"[:140],time.time()-t0
def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    global IRONLY; o=dict(a.split("=") for a in sys.argv[1:] if "=" in a); IRONLY="ironly" in o; p=[a for a in sys.argv[1:] if "=" not in a]; year,tag=p[0],p[1]; W=int(p[2]) if len(p)>2 else 3; lim=float(p[3])*60 if len(p)>3 else 1e9; out=ME+"/out/gap_"+tag; t0=time.time()
    d=pd.read_csv(f"{ME}/out/{tag}_colour.done",sep=" ",header=None,names=["e","n","f","km"]).drop_duplicates(["e","n"],keep="last"); d=d[(d.km>0)&(d.km<.0396)]; J=S3.jobs(year,"both","nrgb"); done=set()
    if os.path.exists(out+".done"): done={tuple(map(int,l.split()[:2])) for l in open(out+".done") if len(l.split())>=5}
    T=[((int(r.e),int(r.n)),J.get((int(r.e),int(r.n)),[]),r.f,3) for r in d.itertuples()]; alone=sum(len(t[1])<2 for t in T); T=[t for t in T if len(t[1])>1 and t[0] not in done]
    if "n" in o: r=np.random.default_rng(int(o.get("seed",1))); T=[T[i] for i in sorted(r.permutation(len(T))[:int(o["n"])])]
    print(tag,len(d),"partly covered cells;",alone,"have no second picture;",len(done),"finished before;",len(T),"to do",flush=True); H=open(out+".done","a"); n=err=0; A=[0.,0.]; C=[0,0]
    with ProcessPoolExecutor(W) as P:
        for i in range(0,len(T),W*8):
            if time.time()-t0>lim: print("stopped at the time limit;",len(T)-i,"left",flush=True); break
            for z in as_completed([P.submit(work,t) for t in T[i:i+W*8]]):
                e,nn,k0,a1,a2,us,R,x,dt=z.result()
                if R is None: err+=1; print("ERR",e,nn,x,flush=True); continue
                n+=1; A[0]+=a1; A[1]+=a2
                for q,(t,nm) in enumerate(zip(R,("ir","colour"))):
                    if len(t): f=f"{out}_{nm}.csv"; t.to_csv(f,mode="a",header=not os.path.exists(f),index=False); C[q]+=len(t)
                H.write(f"{e} {nn} {k0:.4f} {a1:.4f} {a2:.4f} {','.join(us) or '-'}\n"); H.flush()
            if (i//(W*8))%6==0: print(time.strftime("%H:%M:%S"),n,"of",len(T),"cells; new ground %.2f km2, new in infrared %.2f km2; %d infrared, %d colour things;"%(A[0],A[1],C[0],C[1]),err,"errors;",round(time.time()-t0),"s",flush=True)
    print("END",n,"cells; new ground %.2f km2, new in infrared %.2f km2; %d infrared, %d colour things;"%(A[0],A[1],C[0],C[1]),err,"failed;",round(time.time()-t0),"s",flush=True)
if __name__=="__main__": main()
