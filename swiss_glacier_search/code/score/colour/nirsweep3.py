"""nirsweep3.py YEAR [workers] [minutes] [ir|colour|both]: combined search of one year's glacier flights (kry-YEAR...) over today's ice, grown by 60 m.
  ir      the infrared finder of nirsweep2.py, unchanged (only flights with an infrared file; 2026 has the bands in the order R,G,B,NIR and is put into the order NIR,R,G,B first)
  colour  things whose colour stands out from the ground (colscan.py), on the infrared file's R,G,B or on the plain picture file, so also for years without infrared
  both    each picture is read once and used for both; ground that only a plain picture shows gets the colour search alone
Each 200 m cell is searched once, on the first flight that has a picture there. Can be stopped and started again: finished cells are kept, cells that failed are tried again (once at the end of the run, and in the next run).
Extra words, in any order after YEAR: conns=N connections for each worker (normal: 8 shared by all workers) | first=rgb / first=nrgb which file the colour search takes first | cells=FILE.csv only these cells (e,n) | only=2025-09-19 only flights with this in their name (a second look on another day; give it a tag of its own) | n=60 seed=1 random cells, a test | tag=NAME other output name
Writes out/ns3_YEAR_ir.csv/.done and out/ns3_YEAR_colour.csv/.done in the folder of this program (.done: e n flight km2), and out/ns3_YEAR_colour_weak.csv = weaker colour spots that do not count as things"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1"); import cv2; cv2.setNumThreads(1)
import sys, json, time; S="/data/glacier_work"; ME=S+"/search/score/colour"; sys.path[:0]=[ME,S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, pandas as pd
import nirscan, fastread
from nirscan import scan
from colscan import colscan, judge
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}; CONNS=3
def bands(fid,kind): return "RGB" if kind=="rgb" else "RGBN" if "rgbn" in K[fid]["nrgb"] else "NRGB"
def icecells(grow=6):
    """lower left corners of all 200 m cells that touch the ice of 2016 to 2020 grown by grow x 10 m"""
    import icenow
    z=np.load(icenow.OUT); M=cv2.dilate(z["M"].astype(np.uint8),np.ones((2*grow+1,)*2,np.uint8)); E0,N1,R=float(z["E0"]),float(z["N1"]),float(z["R"]); q=int(200/R); h,w=M.shape[0]//q,M.shape[1]//q
    B=M[:h*q,:w*q].reshape(h,q,w,q).max((1,3)); y,x=np.nonzero(B); return [(int(E0+a*200),int(N1-(b+1)*200)) for a,b in zip(x,y)]
def jobs(year,mode,first,only=""):
    """cell -> list of (flight, file) to try, in this order; only = part of the flight's name, e.g. 2025-09-19"""
    from shapely.geometry import shape, box
    from shapely.ops import transform
    from shapely.strtree import STRtree
    from pyproj import Transformer
    T=Transformer.from_crs(4326,2056,always_xy=True); I=icecells(); X=[box(e,n,e+200,n+200) for e,n in I]; tree=STRtree(X); C={}
    order=["nrgb"] if mode=="ir" else ["rgb","nrgb"] if mode=="colour" and first=="rgb" else ["nrgb","rgb"]
    for kind in order:
        for k in sorted(K.values(),key=lambda k:k["id"]):
            if not (k["id"].startswith("kry-"+year) and only in k["id"] and k[kind] and k["geometry"]): continue
            g=transform(T.transform,shape(k["geometry"])).buffer(0)
            for i in tree.query(g,predicate="intersects"): C.setdefault(I[int(i)],[]).append((k["id"],kind))
    return C
def infra(d,b,fid,e,n):
    if b=="RGBN": d=dict(d,img=d["img"][...,[3,0,1,2]])
    nirscan.read=lambda *a,**k: d                                                # the finder gets the picture that is already here
    T,km=scan(K[fid],e,n,e+200,n+200,lo=1.4,amin=.08); return T[(T.nir_r>=1.45)&(T.share<=.08)] if len(T) else T
def work(a):
    (e,n),fl,want,conns=a; res={}; t0=time.time(); best={w:(None,0.) for w in want}; D={}; mb=0
    try:
        for fid,kind in fl:
            use=[w for w in want if w not in res and not(w=="ir" and kind=="rgb")]
            if not use: continue
            d=fastread.read(K[fid][kind],e-6.,n-6.,e+206.,n+206.,conns=conns); v=d["valid"]; r=d["res"]; m=int(6./r); km=float(v[m:-m,m:-m].mean())*.04
            for w in use:
                if km>best[w][1]: best[w]=((fid,kind),km); D[w]=d
                if km>.02: res[w]=1
            if len(res)==len(want): break
        out={}
        for w in want:
            if best[w][0] is None: out[w]=("none",0.,pd.DataFrame(),pd.DataFrame()); continue
            (fid,kind),km=best[w]; b=bands(fid,kind)
            if w=="ir": out[w]=(fid,km,infra(D[w],b,fid,e,n),pd.DataFrame())
            else:
                T=colscan(D[w],b,e,n,e+200,n+200,fid); T=T.assign(file=kind) if len(T) else T; good,weak=judge(T,e,n,e+200,n+200); out[w]=(fid+("" if kind=="nrgb" else ":rgb"),km,good,weak)
        return e,n,out,None,time.time()-t0
    except Exception as x: return e,n,None,f"{type(x).__name__} {x}"[:140],time.time()-t0
def main():
    from concurrent.futures import ProcessPoolExecutor, as_completed
    opt={a.split("=")[0]:a.split("=")[1] for a in sys.argv[2:] if "=" in a}; pos=[a for a in sys.argv[2:] if "=" not in a]; mode=next((a for a in pos if a in("ir","colour","both")),"both"); num=[float(a) for a in pos if a not in("ir","colour","both")]
    year=sys.argv[1]; W=int(num[0]) if num else 3; limit=num[1]*60 if len(num)>1 else 1e9; t0=time.time(); conns=int(opt.get("conns",max(2,8//W))); parts=["ir","colour"] if mode=="both" else [mode]; tag=opt.get("tag",f"ns3_{year}"); out=ME+"/out/"+tag; os.makedirs(ME+"/out",exist_ok=True)
    C=jobs(year,mode,opt.get("first","nrgb"),opt.get("only","")); done={}
    for w in parts:
        f=f"{out}_{w}.done"; done[w]={tuple(map(int,l.split()[:2])) for l in open(f) if len(l.split())>=4} if os.path.exists(f) else set()
    J=[(c,f,[w for w in parts if c not in done[w]]) for c,f in C.items()]
    if "cells" in opt: q=pd.read_csv(opt["cells"]); q={(int(a),int(b)) for a,b in zip(q.e,q.n)}; J=[j for j in J if j[0] in q]
    if "n" in opt: r=np.random.default_rng(int(opt.get("seed",1))); J=sorted(J,key=lambda j:j[0]); J=[J[i] for i in sorted(r.permutation(len(J))[:int(opt["n"])])]
    todo=sorted((j for j in J if j[2]),key=lambda j:(j[1][0],j[0])); print(year,mode,len(C),"cells on ice under a flight;",len(J)-len(todo),"finished before,",len(todo),"to do; workers",W,"with",conns,"connections each",flush=True)
    n=0; km={w:0. for w in parts}; sp={w:0 for w in parts}; err=0; stop=False; H={w:open(f"{out}_{w}.done","a") for w in parts}
    def table(T,name):
        if len(T): f=f"{out}_{name}.csv"; T.to_csv(f,mode="a",header=not os.path.exists(f),index=False)
    def go(J,label):
        nonlocal n,err,stop; bad=[]; p=ProcessPoolExecutor(W); broken=False
        for i in range(0,len(J),W*6):
            if time.time()-t0>limit: print("stopped at the time limit;",len(J)-i,"cells left",flush=True); stop=True; break
            if broken: p.shutdown(wait=False,cancel_futures=True); p=ProcessPoolExecutor(W); broken=False; print("a worker had died: new workers",flush=True)
            Q={p.submit(work,(*j,conns)):j for j in J[i:i+W*6]}
            for z in as_completed(Q):
                try: e,nn,R,x,dt=z.result()
                except Exception as y: e,nn=Q[z][0]; R=None; x=f"{type(y).__name__} {y}"[:140]; broken=True
                if R is None: err+=1; bad.append(Q[z]); print("ERR",e,nn,x,flush=True); continue           # not marked as done: tried again
                n+=1
                for w,(fid,k,T,weak) in R.items(): table(T,w); table(weak,w+"_weak"); km[w]+=k; sp[w]+=len(T); H[w].write(f"{e} {nn} {fid} {k:.4f}\n"); H[w].flush()
            if (i//(W*6))%10==0: print(time.strftime("%H:%M:%S"),label,n,"of",len(todo),"cells;"," ; ".join(f"{w} {km[w]:.1f} km2 {sp[w]} spots" for w in parts),";",err,"errors;",round(time.time()-t0),"s",flush=True)
        p.shutdown(wait=not broken,cancel_futures=True)
        return bad
    bad=go(todo,"")
    if bad and not stop: print("second try for",len(bad),"cells",flush=True); bad=go(bad,"again")
    print("finished run:" if stop or bad else "done:",n,"cells;"," ; ".join(f"{w} {km[w]:.1f} km2 {sp[w]} spots" for w in parts),";",len(bad),"cells failed;",round(time.time()-t0),"s",flush=True)
if __name__=="__main__": main()
