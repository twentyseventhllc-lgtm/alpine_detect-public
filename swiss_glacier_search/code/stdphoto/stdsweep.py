"""stdsweep.py [workers] [minutes] [key=value ...]: searches the countrywide 25 cm photos (SWISSIMAGE, newest photo of each 1 km tile) with the network trained for them, on today's ice grown by 60 m.
Run it with S/cenv/bin/python -u -W ignore.   Pattern: search/net/model/netsweep.py.  Can be stopped (also killed) and started again with the same line: finished cells are kept, cells that failed are tried again (once at the end of the run and in the next run).
keys: cells=FILE.csv cells to search, columns E,N = lower left corner of 200 m cells (normal: the 30,994 cells of search/net/passes/never.csv) | conns=N connections of each worker (normal: 8 shared by all workers) | tag=NAME output name (normal std25) | n=60 seed=1 random cells, a test | net=FILE.pt (normal: w/std25.pt) | low=NUMBER review=NUMBER other limits than those of limits25.json | rows=5 rows of cells for one task of a worker
Writes in the folder out/ of this program:
  TAG.csv    one line for every thing above the low limit: E,N,score,extent,area,R,G,B (against the ground round it),bright,colour,ground,n15 (other things within 15 m),photo (year; 2023+2021 = mosaic over a tile border),cE,cN,review (1 = above the review limit)
  TAG.done   one line for every finished cell: E N photo km2(ice + 60 m that has a picture) things seconds mark
             mark: ok | part (more than 2 % of the ice + 60 m of the cell has no picture; the rest was searched) | none (no picture at all, nothing searched) | off (cell without ice + 60 m)
  TAG.failed the cells that could not be read or searched at the end of the last run, with the reason (an empty file = none); they are not in TAG.done
  TAG.crops.db   raw 16 x 16 m pictures (160 x 160 pixels of 10 cm, JPEG 95) of the things above the review limit;  in Python: import stdsweep; img=stdsweep.crop('std25',E,N)"""
import os; os.environ["OMP_NUM_THREADS"]="1"; os.environ["OPENBLAS_NUM_THREADS"]="1"; os.environ.setdefault("MALLOC_MMAP_THRESHOLD_","4000000000"); os.environ.setdefault("MALLOC_TRIM_THRESHOLD_","8000000000")
import sys,json,time,sqlite3; S="/data/glacier_work"; ME=os.path.dirname(os.path.abspath(__file__)); sys.path[:0]=[ME,S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd; cv2.setNumThreads(1); OUT=ME+"/out"; M=6.; NET=None; COL="E,N,score,extent,area,R,G,B,bright,colour,ground,n15,photo,cE,cN,review".split(",")
def crop(tag,E,N):
    """raw picture of a thing (R,G,B), E, N as in the table"""
    c=sqlite3.connect(f"{OUT}/{tag}.crops.db"); r=c.execute("select jpg from crops where k=?",(f"{E:.1f}_{N:.1f}",)).fetchone(); c.close(); return None if r is None else cv2.imdecode(np.frombuffer(r[0],np.uint8),1)[...,::-1]
def limits():
    q=json.load(open(ME+"/limits25.json"))["all"]; return float(q["low"]),float(q["review"])
def start(net,conns,watch=False):
    if watch:                                                             # a worker ends by itself when the main program has been stopped or killed
        import threading; pp=os.getppid()
        def w():
            while os.getppid()==pp: time.sleep(2)
            os._exit(1)
        threading.Thread(target=w,daemon=True).start()
    global NET; import torch; torch.set_num_threads(1); from look2 import open_net; NET=open_net(net); import fastread; fastread.pool(conns)
def strip(Es,n,conns):
    """picture of a row of cells with 6 m margin, 10 cm pixels as delivered, over tile borders, newest photo of every tile -> picture, where there is a picture, years"""
    from std import read; e0,e1=min(Es),max(Es)+200; return read(e0-M,n-M,e1+M,n+200+M,0,None,conns)
def photo(e,n):
    """years of the photos of a cell with its margin; the photo of the cell itself first"""
    from std import href; y0=href(int(e)//1000,int(n)//1000)[0]; Y={href(int(a)//1000,int(b)//1000)[0] for a in (e-M,e+206) for b in (n-M,n+206)}-{None,y0}; return "+".join(map(str,([y0] if y0 else [])+sorted(Y,reverse=True))) or "none"
def icekm(e,n):
    from cells25 import maskkm; return maskkm(e,n,np.ones((2120,2120),bool))
def cellrun(img,valid,e,n,fid,low,review):
    """search in one cell (2120 x 2120 pixels of 10 cm with 6 m margin) -> km2 seen, lines, crops"""
    from infer import describe; from cells25 import maskkm,on,MOST
    km=maskkm(e,n,valid); P=[p[:3] for p in NET.find(img,valid,most=MOST,ok=lambda q,w:60<=q<2060 and 60<=w<2060 and on(e-M+w*.1,n+200+M-q*.1)) if p[2]>=low]; R=[]; C=[]             # first look at the whole cell, second look at its strongest places
    for r,c,s in P:
        if not(60<=r<2060 and 60<=c<2060): continue
        E,N=round(e-M+c*.1,1),round(n+200+M-r*.1,1)
        if not on(E,N): continue
        d=describe(img,valid,r,c); k=int(s>=review); R.append((E,N,round(s,2),d["extent"],d["area"],d["R"],d["G"],d["B"],d["bright"],d["colour"],d["ground"],sum(1 for p in P if (p[0]-r)**2+(p[1]-c)**2<150**2)-1,fid,e,n,k))
        if k: y,x=int(round(r)),int(round(c)); q=cv2.copyMakeBorder(img,80,80,80,80,cv2.BORDER_CONSTANT)[y:y+160,x:x+160]; C.append((f"{E:.1f}_{N:.1f}",cv2.imencode(".jpg",q[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,95,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])[1].tobytes()))
    return km,R,C
def row(j,got):
    """one row of cells -> results; got = (picture, seen, years) already read"""
    n,Es,low,review,conns=j; out=[]; nt=0.; A,V,Y=got; e0=min(Es)
    try:
        for e in Es:
            t=time.time(); x=int(round((e-e0)/.1)); a,v=A[:,x:x+2120],V[:,x:x+2120]; full=icekm(e,n)
            if full<=0: out.append((e,n,photo(e,n),0.,[],[],0.,"off")); continue
            if v[60:2060,60:2060].mean()<.001: out.append((e,n,"none",0.,[],[],0.,"none")); continue
            fid=photo(e,n); km,R,C=cellrun(np.ascontiguousarray(a),v,e,n,fid,low,review); dt=time.time()-t; nt+=dt; out.append((e,n,fid,km,R,C,dt,"ok" if km>=.98*full else "part" if km>0 else "none"))
        return out,None,0.,nt
    except Exception as x: return out,f"{type(x).__name__} {x}"[:140],0.,nt
def work(rows):
    """a few rows of cells: the next row is read while the network works on the present one -> list of results, one for each row"""
    import threading,queue; Q=queue.Queue(1); O=[]
    def reader():
        for n,Es,low,review,conns in rows:
            t=time.time()
            for k in range(3):                                            # three tries: a single broken read must not lose cells
                try: r=(strip(Es,n,conns),None); break
                except Exception as x: r=(None,f"{type(x).__name__} {x}"[:140]); time.sleep(2.*k+1)
            Q.put((*r,time.time()-t))
    threading.Thread(target=reader,daemon=True).start()
    for j in rows:
        P,err,rd=Q.get()
        if err: O.append(([],err,rd,0.)); continue
        out,err,_,nt=row(j,P); P=None; O.append((out,err,rd,nt))
    return O
def main():
    from concurrent.futures import ProcessPoolExecutor,wait,FIRST_COMPLETED; import multiprocessing as mp
    opt={a.split("=",1)[0]:a.split("=",1)[1] for a in sys.argv[1:] if "=" in a}; pos=[a for a in sys.argv[1:] if "=" not in a]; W=int(opt.get("workers",pos[0] if pos else 3)); lim=float(opt.get("minutes",pos[1] if len(pos)>1 else 1e8))*60; t0=time.time(); conns=int(opt.get("conns",max(1,8//W))); tag=opt.get("tag","std25"); net=opt.get("net",ME+"/w/std25.pt"); low,review=(float(opt["low"]),float(opt["review"])) if "low" in opt and "review" in opt else limits(); low=float(opt.get("low",low)); review=float(opt.get("review",review)); ROWS=int(opt.get("rows",5)); os.makedirs(OUT,exist_ok=True); base=f"{OUT}/{tag}"; TILE=opt.get("order","tile")
    T=pd.read_csv(opt.get("cells",S+"/search/net/passes/never.csv")); T=T.drop_duplicates(["E","N"])
    if "n" in opt: T=T.sample(n=min(int(opt["n"]),len(T)),random_state=int(opt.get("seed",1)))
    bad_=[(a,b) for a,b in zip(T.E,T.N) if a%200 or b%200]
    if bad_: sys.exit(f"{len(bad_)} cells do not lie on the 200 m grid, first {bad_[0]}")
    done={tuple(map(int,l.split()[:2])) for l in open(base+".done") if l.endswith("\n") and len(l.split())==7} if os.path.exists(base+".done") else set(); todo=[(int(a),int(b)) for a,b in zip(T.E,T.N) if (int(a),int(b)) not in done]
    if os.path.exists(base+".done"):                                              # a line that was cut off when the program was killed is taken out
        L=[l for l in open(base+".done") if l.endswith("\n") and len(l.split())==7]; open(base+".done.tmp","w").writelines(L); os.replace(base+".done.tmp",base+".done")
    if os.path.exists(base+".csv"):                                               # lines of cells that were not finished (stopped in between) are taken out again
        q=pd.read_csv(base+".csv",on_bad_lines="skip"); k=[(a,b) in done for a,b in zip(pd.to_numeric(q.cE,errors="coerce").fillna(0).astype(int),pd.to_numeric(q.cN,errors="coerce").fillna(0).astype(int))] if len(q) else []
        q=q[np.array(k,bool)&q.review.notna().values] if len(q) else q; q.to_csv(base+".csv.tmp",index=False); os.replace(base+".csv.tmp",base+".csv")
    def rows(cells):
        """neighbouring cells of one row of one tile together (the blocks of a file lie row by row); rows ordered by tile, so that the header of a file is read once"""
        J=[]
        for e,n in sorted(cells,key=lambda c:(c[1]//1000,c[0]//1000,-c[1],c[0])):
            if J and J[-1][0]==n and e-J[-1][1][-1]==200 and e//1000==J[-1][1][0]//1000: J[-1][1].append(e)
            else: J.append((n,[e]))
        return J
    def tasks(J):
        """up to ROWS rows of the same tile for one task"""
        O=[]
        for j in J:
            k=(j[0]//1000,j[1][0]//1000)
            if O and O[-1][0]==k and len(O[-1][1])<ROWS: O[-1][1].append(j)
            else: O.append((k,[j]))
        return [o[1] for o in O]
    J=rows(todo); print(f"{tag}: {len(T)} cells, {len(T)-len(todo)} finished before, {len(todo)} to do in {len(J)} reads; {W} workers with {conns} connections; limits {low} {review}; {os.path.basename(net)}",flush=True)
    db=sqlite3.connect(base+".crops.db",timeout=60); db.execute("create table if not exists crops(k text primary key, jpg blob)"); D=open(base+".done","a"); st=dict(n=0,km=0.,things=0,rev=0,rd=0.,nt=0.,none=0,part=0); ctx=mp.get_context("spawn"); mk=lambda: ProcessPoolExecutor(W,mp_context=ctx,initializer=start,initargs=(net,conns,True)); stop=False; WHY={}
    def go(J,label):
        """gives the workers new rows as soon as they are free (two tasks per worker are out at any time)"""
        nonlocal stop; bad=[]; p=mk(); tl=time.time(); T=tasks(J); nx=0; Q={}; died=0
        def book(q,res):
            R=[r for out,_,_,_ in res for o in out for r in o[4]]
            if R: pd.DataFrame(R,columns=COL).to_csv(base+".csv",mode="a",header=not os.path.exists(base+".csv") or os.path.getsize(base+".csv")==0,index=False)
            C=[c for out,_,_,_ in res for o in out for c in o[5]]
            if C: db.executemany("insert or replace into crops values(?,?)",C); db.commit()
            for j,(out,err,rd,nt) in zip(q,res):
                for e,n,fid,km,r,c,dt,mark in out: D.write(f"{e} {n} {fid} {km:.4f} {len(r)} {dt:.2f} {mark}\n"); st["n"]+=1; st["km"]+=km; st["things"]+=len(r); st["rev"]+=sum(q_[-1] for q_ in r); st["none"]+=mark=="none"; st["part"]+=mark=="part"; WHY.pop((e,n),None)
                st["rd"]+=rd; st["nt"]+=nt; ok={o[0] for o in out}; rest=[(e,j[0]) for e in j[1] if e not in ok]
                if rest: print("ERR",j[0],[e for e,_ in rest],err,flush=True); bad.extend(rest); WHY.update({c:err or "no answer" for c in rest})
            D.flush(); os.fsync(D.fileno())
        while Q or (nx<len(T) and not stop):
            if nx<len(T) and not stop and time.time()-t0>lim: print("time limit;",sum(len(j[1]) for q in T[nx:] for j in q),"cells left; the running ones are finished",flush=True); stop=True
            while nx<len(T) and len(Q)<W*2 and not stop: Q[p.submit(work,[(*j,low,review,conns) for j in T[nx]])]=T[nx]; nx+=1
            if not Q: break
            broken=False
            for z in wait(Q,return_when=FIRST_COMPLETED).done:
                q=Q.pop(z)
                try: res=z.result()
                except Exception as x: book(q,[([],f"{type(x).__name__} {x}"[:140],0.,0.)]*len(q)); broken=True; continue
                book(q,res)
            if broken:
                for q in Q.values(): book(q,[([],"lost with the worker that died",0.,0.)]*len(q))
                Q={}; p.shutdown(wait=False,cancel_futures=True); died+=1; print("a worker had died: new workers",flush=True)
                if died>20: print("too many workers died: stop",flush=True); stop=True; bad.extend((e,j[0]) for q in T[nx:] for j in q for e in j[1])
                p=mk()
            if time.time()-tl>45 or not Q: tl=time.time(); dt=time.time()-t0; print(time.strftime("%H:%M:%S"),label,f"{st['n']} of {len(todo)} cells; {st['km']:.1f} km2; {st['things']} things ({st['things']/max(st['km'],.01):.0f} per km2), {st['rev']} for review ({st['rev']/max(st['km'],.01):.1f} per km2); {st['none']} without a picture, {st['part']} in part; {len(bad)} failed; {dt:.0f} s, {dt/max(st['n'],1):.2f} s per cell (in one worker: reading {st['rd']/max(st['n'],1):.2f}, network {st['nt']/max(st['n'],1):.2f} s, at the same time)",flush=True)
        p.shutdown(wait=True,cancel_futures=True); return bad
    bad=go(J,"")
    if bad and not stop: print("second try for",len(bad),"cells",flush=True); bad=go(rows(bad),"again")
    pd.DataFrame([(e,n,WHY.get((e,n),"")) for e,n in dict.fromkeys(bad)],columns=["E","N","reason"]).to_csv(base+".failed",index=False)
    print("finished run:" if stop or bad else "done:",st["n"],"cells;",round(st["km"],2),"km2;",st["things"],"things;",st["rev"],"for review;",st["none"],"cells without a picture;",st["part"],"in part;",len(bad),"cells failed;",round(time.time()-t0),"s",flush=True); db.close()
if __name__=="__main__": main()
