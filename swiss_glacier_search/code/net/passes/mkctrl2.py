"""mkctrl.py SET N SECONDS [seed]: test bodies for the review of a pass: random places on ice + 60 m of the pass's squares, one or two artificial remains painted into the raw picture (48 m), then the same search as the pass uses.
 -> ctrl_SET.csv (one line per painted thing: found or not, score, kind, clothing, light ...) and ctrl_SET.db (raw 16 m crops round the found place, same form as the pass's crops). Goes on after a stop."""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,time,json,sqlite3; S="/data/glacier_work"; M=S+"/search/net/model"; P=S+"/search/net/passes/"; sys.path[:0]=[M,S+"/search",S+"/search/net/paint"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd,cv2; cv2.setNumThreads(1); s,n,lim=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]); seed=int(sys.argv[4]) if len(sys.argv)>4 else 1
import netsweep as W, paintnet as PN, fastread; from second import find; from runcells import on; import torch; torch.set_num_threads(1)
W.start(M+"/w/final_2026-12-27.pt",3); L=json.load(open(M+"/limits.json")); f=f"{P}ctrl_{s}.csv"; db=sqlite3.connect(f"{P}ctrl_{s}.db"); db.execute("create table if not exists crops(k text primary key, jpg blob)")
A=pd.read_csv(os.environ.get("ALL",P+"all.csv")); A=A[(A.set==s)&(A.cover>.5)].sample(n=n,weights="ice",random_state=seed,replace=False).reset_index(drop=True); R=pd.read_csv(f).to_dict("records") if os.path.exists(f) else []; have={r["i"] for r in R}|set(json.load(open(P+f"ctrl_{s}.tried")) if os.path.exists(P+f"ctrl_{s}.tried") else []); t0=time.time(); tried=sorted(have); kc=[(a,b) for a in PN.REMAINS for b in PN.CLOTHES]
def save(): pd.DataFrame(R).to_csv(f,index=False); json.dump(sorted(set(int(x) for x in tried)),open(P+f"ctrl_{s}.tried","w")); db.commit()
for i,r in enumerate(A.itertuples()):
    if i in have: continue
    if time.time()-t0>lim: break
    rng=np.random.default_rng([seed,i]); tried.append(i); spot=None
    for _ in range(40):
        E,N=r.E+rng.uniform(10,190),r.N+rng.uniform(10,190)
        if on(E,N): spot=(round(E),round(N)); break
    if spot is None: continue
    E,N=spot
    try: d=fastread.read(W.K[r.flight],E-24,N-24,E+24,N+24,conns=3)
    except Exception as x: print("ERR",repr(x)[:80]); tried.pop(); continue
    a,v,res=d["img"][...,:3],d["valid"].astype(bool),d["res"]
    if abs(res/.1-1)>.02: a=cv2.resize(a,(480,480),interpolation=cv2.INTER_CUBIC); v=cv2.resize(v.astype(np.uint8),(480,480))>0   # 25 cm pictures are searched the same way
    a=np.ascontiguousarray(a); h,w=a.shape[:2]
    if v.mean()<.97: continue
    q0,q1=max(0,h//2-130),max(0,w//2-130); sub=a[q0:q0+260,q1:q1+260].copy(); E0,N1=float(d["E0"]),float(d["N1"]); k=kc[(i*5+i//28)%28]
    try: new,th,lb=PN.paint_window(sub,dict(flight=r.flight,E0=E0+q1*.1,N1=N1-q0*.1,res=.1),rng,kinds=[k],n_harmless=0)
    except Exception as x: print("PAINT",repr(x)[:100]); continue
    if not th: continue
    b=a.copy(); b[q0:q0+260,q1:q1+260]=new; t=th[0]; yy,xx=np.nonzero(lb==1); y,x=yy.mean()+q0,xx.mean()+q1; F=[p for p in find(W.NET,b,v)]; low=L.get(str(r.year),L["all"])["low"]; best=None
    for p in F:
        dd=np.min(np.hypot(yy+q0-p[0],xx+q1-p[1])) if len(yy) else 99
        if dd<8 and (best is None or p[2]>best[2]): best=p
    sc=float(best[2]) if best is not None else -9.; ok=int(sc>=low); e=dict(i=i,year=r.year,flight=r.flight,cE=r.E,cN=r.N,E=round(E0+x*.1,1),N=round(N1-y*.1,1),kind=t["kind"],clothing=t["clothing"],light=t["light"],area=t["area"],contrast=t.get("contrast"),z=t.get("z"),cover=t.get("cover"),setting=t.get("setting"),score=round(sc,2),found=ok,fE=np.nan,fN=np.nan)
    if ok:
        fy,fx=int(round(best[0])),int(round(best[1])); e["fE"],e["fN"]=round(E0+fx*.1,1),round(N1-fy*.1,1); c=cv2.copyMakeBorder(b,80,80,80,80,cv2.BORDER_CONSTANT)[fy:fy+160,fx:fx+160]; db.execute("insert or replace into crops values(?,?)",(f"{e['fE']:.1f}_{e['fN']:.1f}",cv2.imencode(".jpg",c[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,95,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1].tobytes()))
    R.append(e)
    if len(R)%25==0: save(); print(i,len(R),"painted",sum(x["found"] for x in R),"found",round(time.time()-t0),"s",flush=True)
save(); D=pd.DataFrame(R); print("END",len(D),"painted, found",round(D.found.mean(),3)); print(D.pivot_table(index="kind",columns="light",values="found",aggfunc=["mean","size"]).round(2).to_string()); print(D.groupby("clothing").found.mean().round(2).to_dict())
