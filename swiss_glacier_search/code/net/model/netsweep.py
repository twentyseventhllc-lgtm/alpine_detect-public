"""netsweep.py YEAR [workers] [minutes] [key=value ...]: searches the plain pictures (R,G,B) of one year's glacier flights with the trained network, on today's ice grown by 60 m.
Run it with S/cenv/bin/python -W ignore.   Cells of 200 m and their flights come from S/search/net/data/cells_YEAR.csv (f1; f2, then f3 only where the one before has no picture).  Can be stopped and started again: finished cells are kept, cells that failed are tried again (once at the end of the run and in the next run).
keys: net=FILE.pt (normal: w/final.pt) | conns=N connections of each worker (normal: 8 shared by all workers) | cells=FILE.csv only these cells (E,N) | n=60 seed=1 random cells, a test | tag=NAME other output name (normal net_YEAR) | low=NUMBER review=NUMBER other limits than those of limits.json | run=5 cells read at once (neighbours in a row, much faster than one by one) | rows=3 rows for one task of a worker (the next row is read while the network works)
Writes in the folder out/ of this program:
  TAG.csv    one line for every thing above the low limit (about 25 per km2): E,N,score,extent,area,R,G,B (against the ground round it),bright (the same, all colours),colour (difference in colour, 0 = same),ground (0..255),n15 (other things within 15 m),flight,cE,cN,review (1 = above the review limit, about 5 per km2)
  TAG.done   one line for every finished cell: E N flight km2(seen, on ice + 60 m) things seconds
  TAG.crops.db   raw 16 x 16 m pictures (160 x 160 pixels, JPEG 95) of the things above the review limit;  in Python: import netsweep; img=netsweep.crop('net_2023',E,N)"""
import os; os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ.setdefault("MALLOC_MMAP_THRESHOLD_","4000000000"); os.environ.setdefault("MALLOC_TRIM_THRESHOLD_","8000000000")
import sys,json,time,sqlite3; S="/data/glacier_work"; ME=S+"/search/net/model"; sys.path[:0]=[ME,S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd; cv2.setNumThreads(1); OUT=ME+"/out"; M=6.; NET=None; COL="E,N,score,extent,area,R,G,B,bright,colour,ground,n15,flight,cE,cN,review".split(",")
def crop(tag,E,N):
    """raw picture of a thing (R,G,B), E, N as in the table"""
    c=sqlite3.connect(f"{OUT}/{tag}.crops.db"); r=c.execute("select jpg from crops where k=?",(f"{E:.1f}_{N:.1f}",)).fetchone(); c.close(); return None if r is None else cv2.imdecode(np.frombuffer(r[0],np.uint8),1)[...,::-1]
def limits(year):
    f=ME+"/limits.json"; L=json.load(open(f)) if os.path.exists(f) else {}; q=L.get(str(year)) or L.get("all") or dict(low=0.,review=2.); return float(q["low"]),float(q["review"])
def start(net,conns,watch=False):
    if watch:                                                             # a worker ends by itself when the main program has been stopped or killed
        import threading; pp=os.getppid()
        def w():
            while os.getppid()==pp: time.sleep(2)
            os._exit(1)
        threading.Thread(target=w,daemon=True).start()
    global NET,K; import torch; torch.set_num_threads(1); from look2 import open_net; NET=open_net(net); K={k["id"]:k["rgb"] for k in json.load(open(S+"/search/kry_all.json")) if k["rgb"]}; import fastread; fastread.pool(conns)
def strip(fid,Es,n,conns):
    """picture of a row of cells with 6 m margin on the 10 cm grid of the map, and where it is seen"""
    import fastread; e0,e1=min(Es),max(Es)+200; d=fastread.read(K[fid],e0-M,n-M,e1+M,n+200+M,conns=conns); a,v,r=d["img"][...,:3],d["valid"],d["res"]; W,H=int(round((e1-e0+2*M)/.1)),int(round((200+2*M)/.1))
    if abs(r/.1-1)>.02: return None,None
    dx,dy=int(round((d["E0"]-(e0-M))/.1)),int(round(((n+200+M)-d["N1"])/.1)); A=np.zeros((H,W,3),np.uint8); V=np.zeros((H,W),bool); h=min(H-max(dy,0),a.shape[0]-max(-dy,0)); w=min(W-max(dx,0),a.shape[1]-max(-dx,0)); s=np.s_[max(dy,0):max(dy,0)+h,max(dx,0):max(dx,0)+w]; t=np.s_[max(-dy,0):max(-dy,0)+h,max(-dx,0):max(-dx,0)+w]; A[s]=a[t]; V[s]=v[t]; return A,V
def cellrun(img,valid,e,n,fid,low,review):
    """search in one cell (2120 x 2120 pixels with margin)"""
    from second import find; from infer import describe; from runcells import maskkm,on
    km=maskkm(e,n,valid); P=[p[:3] for p in find(NET,img,valid) if p[2]>=low]; R=[]; C=[]             # first look at the whole cell, second look at its strongest places
    for r,c,s in P:
        if not(60<=r<2060 and 60<=c<2060): continue
        E,N=round(e-M+c*.1,1),round(n+200+M-r*.1,1)
        if not on(E,N): continue
        d=describe(img,valid,r,c); k=int(s>=review); R.append((E,N,round(s,2),d["extent"],d["area"],d["R"],d["G"],d["B"],d["bright"],d["colour"],d["ground"],sum(1 for p in P if (p[0]-r)**2+(p[1]-c)**2<150**2)-1,fid,e,n,k))
        if k: y,x=int(round(r)),int(round(c)); q=cv2.copyMakeBorder(img,80,80,80,80,cv2.BORDER_CONSTANT)[y:y+160,x:x+160]; C.append((f"{E:.1f}_{N:.1f}",cv2.imencode(".jpg",q[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,95,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])[1].tobytes()))
    return km,R,C
def row(j,first):
    """one row of cells -> results; first = (picture, seen) of the first flight, already read; a cell without a picture on the first flight is tried on the next ones"""
    n,cells,low,review,conns=j; out=[]; left=[(e,[f for f in fl if f]) for e,fl in cells]; rd=nt=0.
    try:
        while left:
            G={}; nxt=[]
            for e,fl in left:
                if fl: G.setdefault(fl[0],[]).append((e,fl))
                else: out.append((e,n,"none",0.,[],[],0.))
            for fid,g in G.items():
                if first is not None: A,V=first; first=None
                else: t=time.time(); A,V=strip(fid,[e for e,_ in g],n,conns); rd+=time.time()-t
                e0=min(e for e,_ in g)
                for e,fl in g:
                    t=time.time()
                    if A is None: nxt.append((e,fl[1:])); continue
                    x=int(round((e-e0)/.1)); a,v=A[:,x:x+2120],V[:,x:x+2120]
                    if v[60:2060,60:2060].mean()<.02 and len(fl)>1: nxt.append((e,fl[1:])); continue
                    if v.mean()<.001: out.append((e,n,fid,0.,[],[],0.)); continue
                    km,R,C=cellrun(np.ascontiguousarray(a),v,e,n,fid,low,review); nt+=time.time()-t; out.append((e,n,fid,km,R,C,time.time()-t))
            left=nxt
        return out,None,rd,nt
    except Exception as x: return out,f"{type(x).__name__} {x}"[:140],rd,nt
def work(rows):
    """a few rows of cells: the next row is read while the network works on the present one -> list of results, one for each row"""
    import threading,queue; Q=queue.Queue(1); O=[]
    def reader():
        for n,cells,low,review,conns in rows:
            t=time.time(); fl=[f for f in cells[0][1] if f]
            try: Q.put((strip(fl[0],[e for e,_ in cells],n,conns) if fl else (None,None),None,time.time()-t))
            except Exception as x: Q.put((None,f"{type(x).__name__} {x}"[:140],time.time()-t))
    threading.Thread(target=reader,daemon=True).start()
    for j in rows:
        P,err,rd=Q.get()
        if err: O.append(([],err,rd,0.)); continue
        out,err,r2,nt=row(j,P); P=None; O.append((out,err,rd+r2,nt))
    return O
def main():
    from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED; import multiprocessing as mp
    opt={a.split("=",1)[0]:a.split("=",1)[1] for a in sys.argv[2:] if "=" in a}; pos=[a for a in sys.argv[2:] if "=" not in a]; year=sys.argv[1]; W=int(pos[0]) if pos else 3; lim=float(pos[1])*60 if len(pos)>1 else 1e9; t0=time.time(); conns=int(opt.get("conns",max(1,8//W))); tag=opt.get("tag",f"net_{year}"); net=opt.get("net",ME+"/w/final.pt"); low,review=limits(year); low=float(opt.get("low",low)); review=float(opt.get("review",review)); RUN=int(opt.get("run",5)); ROWS=int(opt.get("rows",3)); os.makedirs(OUT,exist_ok=True); base=f"{OUT}/{tag}"
    T=pd.read_csv(f"{S}/search/net/data/cells_{year}.csv",keep_default_na=False)
    if "cells" in opt: q=pd.read_csv(opt["cells"]); q={(int(a),int(b)) for a,b in zip(q.E,q.N)}; T=T[[(int(a),int(b)) in q for a,b in zip(T.E,T.N)]]
    if "n" in opt: T=T.sample(n=min(int(opt["n"]),len(T)),random_state=int(opt.get("seed",1)))
    done={tuple(map(int,l.split()[:2])) for l in open(base+".done") if len(l.split())>=6} if os.path.exists(base+".done") else set(); todo=[(int(r.E),int(r.N),(r.f1,r.f2,r.f3)) for r in T.itertuples() if (int(r.E),int(r.N)) not in done]
    if done and os.path.exists(base+".csv"):                                      # lines of cells that were not finished (stopped in between) are taken out again
        q=pd.read_csv(base+".csv"); k=[(int(a),int(b)) in done for a,b in zip(q.cE,q.cN)]
        if not all(k): q[k].to_csv(base+".csv",index=False)
    def rows(cells):
        """neighbouring cells of one row and one first flight together"""
        J=[]; 
        for e,n,f in sorted(cells,key=lambda c:(c[2][0],-c[1],c[0])):
            if J and J[-1][0]==n and J[-1][1][-1][1][0]==f[0] and e-J[-1][1][-1][0]==200 and len(J[-1][1])<RUN: J[-1][1].append((e,f))
            else: J.append((n,[(e,f)]))
        return J
    J=rows(todo); print(f"{year}: {len(T)} cells, {len(T)-len(todo)} finished before, {len(todo)} to do in {len(J)} reads; {W} workers with {conns} connections; limits {low} {review}; {os.path.basename(net)}",flush=True)
    db=sqlite3.connect(base+".crops.db"); db.execute("create table if not exists crops(k text primary key, jpg blob)"); D=open(base+".done","a"); st=dict(n=0,km=0.,things=0,rev=0,rd=0.,nt=0.); ctx=mp.get_context("spawn"); mk=lambda: ProcessPoolExecutor(W,mp_context=ctx,initializer=start,initargs=(net,conns,True)); stop=False
    def go(J,label):
        """gives the workers new rows as soon as they are free (two tasks of ROWS rows per worker are out at any time)"""
        nonlocal stop; bad=[]; p=mk(); tl=time.time(); T=[J[i:i+ROWS] for i in range(0,len(J),ROWS)]; nx=0; Q={}
        def book(q,res):
            nonlocal bad
            R=[r for out,_,_,_ in res for o in out for r in o[4]]
            if R: pd.DataFrame(R,columns=COL).to_csv(base+".csv",mode="a",header=not os.path.exists(base+".csv"),index=False)
            C=[c for out,_,_,_ in res for o in out for c in o[5]]
            if C: db.executemany("insert or replace into crops values(?,?)",C); db.commit()
            for j,(out,err,rd,nt) in zip(q,res):
                for e,n,fid,km,r,c,dt in out: D.write(f"{e} {n} {fid} {km:.4f} {len(r)} {dt:.2f}\n"); st["n"]+=1; st["km"]+=km; st["things"]+=len(r); st["rev"]+=sum(q_[-1] for q_ in r)
                st["rd"]+=rd; st["nt"]+=nt; ok={o[0] for o in out}; rest=[(e,j[0],f) for e,f in j[1] if e not in ok]
                if err: print("ERR",j[0],[e for e,_,_ in rest],err,flush=True); bad+=rest
            D.flush()
        while Q or (nx<len(T) and not stop):
            if nx<len(T) and not stop and time.time()-t0>lim: print("time limit;",sum(len(j[1]) for q in T[nx:] for j in q),"cells left; the running ones are finished",flush=True); stop=True
            while nx<len(T) and len(Q)<W*2 and not stop: Q[p.submit(work,[(*j,low,review,conns) for j in T[nx]])]=T[nx]; nx+=1
            if not Q: break
            broken=False
            for z in wait(Q,return_when=FIRST_COMPLETED).done:
                q=Q.pop(z)
                try: book(q,z.result())
                except Exception as x: book(q,[([],f"{type(x).__name__} {x}"[:140],0.,0.)]*len(q)); broken=True
            if broken:
                for q in Q.values(): book(q,[([],"lost with the worker that died",0.,0.)]*len(q))
                Q={}; p.shutdown(wait=False,cancel_futures=True); p=mk(); print("a worker had died: new workers",flush=True)
            if time.time()-tl>45 or not Q: tl=time.time(); dt=time.time()-t0; print(time.strftime("%H:%M:%S"),label,f"{st['n']} of {len(todo)} cells; {st['km']:.1f} km2; {st['things']} things ({st['things']/max(st['km'],.01):.0f} per km2), {st['rev']} for review ({st['rev']/max(st['km'],.01):.1f} per km2); {len(bad)} failed; {dt:.0f} s, {dt/max(st['n'],1):.2f} s per cell (in one worker: reading {st['rd']/max(st['n'],1):.2f}, network {st['nt']/max(st['n'],1):.2f} s, at the same time)",flush=True)
        p.shutdown(wait=True,cancel_futures=True); return bad
    bad=go(J,"")
    if bad and not stop: print("second try for",len(bad),"cells",flush=True); bad=go(rows(bad),"again")
    print("finished run:" if stop or bad else "done:",st["n"],"cells;",round(st["km"],2),"km2;",st["things"],"things;",st["rev"],"for review;",len(bad),"cells failed;",round(time.time()-t0),"s",flush=True); db.close()
if __name__=="__main__": main()
