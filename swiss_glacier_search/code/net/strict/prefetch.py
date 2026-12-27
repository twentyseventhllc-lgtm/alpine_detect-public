"""prefetch.py TAG_PART[,TAG_PART..] SECONDS [THREADS]: fills cache/ with all windows (20 m) of all places of the lists; grouped by photo so that the file headers are read once"""
import sys,time,threading; from lib import *; from concurrent.futures import ThreadPoolExecutor
P=sys.argv[1].split(","); lim=float(sys.argv[2]); th=int(sys.argv[3]) if len(sys.argv)>3 else 5; J={}; t0=time.time(); Q=pd.concat([pd.read_csv(f"{HERE}{p}/list.csv") for p in P]); st=dict(n=0,err=0,have=0); lk=threading.Lock()
for q in Q.itertuples():
    for k in flights(q.E,q.N): kind="nrgb" if k["nrgb"] and k["day"][:4]>="2024" else "rgb"; J.setdefault((k["id"],kind),[]).append((k["id"],kind,q.E,q.N))
    for y,h in tiles(q.E,q.N): J.setdefault((f"std{y}",h),[]).append((f"std{y}",h,q.E,q.N))
L=sorted(J.values(),key=lambda v:-len(v)); print(len(Q),"places",len(L),"photos",sum(map(len,L)),"windows",round(time.time()-t0),"s",flush=True)
def job(v):
    for a in v:
        if time.time()-t0>lim: return
        f=f"{CACHE}{a[0]}_{a[1] if a[0][:3]!='std' else 'rgb'}_{a[2]:.1f}_{a[3]:.1f}_10.npz"
        if os.path.exists(f):
            with lk: st["have"]+=1
            continue
        try: win(a[0],a[1],a[2],a[3],10.,2)
        except Exception as x:
            with lk: st["err"]+=1
            if st["err"]<6: print("ERR",a[:2],repr(x)[:100],flush=True)
            continue
        with lk:
            st["n"]+=1
            if st["n"]%400==0: print(st,round(time.time()-t0),"s",flush=True)
with ThreadPoolExecutor(th) as p: list(p.map(job,L))
print("END",st,"of",sum(map(len,L)),round(time.time()-t0),"s",flush=True)
