"""fetch.py SET SECONDS [n=] [par=2] [conns=2]: reads the 212 m squares of list_SET.csv (10 cm level and 20 cm overview) into the byte store store_SET.db; fetched_SET.csv keeps the finished ones; goes on after a stop"""
import sys,time,os; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import cache,pandas as pd; from concurrent.futures import ThreadPoolExecutor
which,lim=sys.argv[1],float(sys.argv[2]); opt=dict(a.split("=") for a in sys.argv[3:]); par,conns=int(opt.get("par",2)),int(opt.get("conns",2)); cache.use(f"{O}/store_{which}.db"); fastread.pool(par*conns); T=pd.read_csv(f"{O}/list_{which}.csv").head(int(opt.get("n",10**9))); f=f"{O}/fetched_{which}.csv"; have=set()
if os.path.exists(f): q=pd.read_csv(f); have=set(zip(q.E,q.N,q.year))
J=[(int(a),int(b),int(y)) for a,b,y in zip(T.E,T.N,T.year) if (a,b,y) not in have]; print(len(J),"to read",flush=True); t0=time.time(); lk=threading.Lock(); n=[0,0]
if not os.path.exists(f): open(f,"w").write("E,N,year,valid,med,std\n")
def one(j):
    e,m,y=j
    if time.time()-t0>lim: return
    try:
        a,v,_=read(e-6,m-6,e+206,m+206,0,y,conns); read(e-6,m-6,e+206,m+206,1,y,conns)
        with lk: open(f,"a").write(f"{e},{m},{y},{v.mean():.4f},{np.median(a[::8,::8]):.0f},{a[::8,::8].std():.1f}\n"); n[0]+=1
        if n[0]%25==0: print(n[0],"cells",n[1],"errors",round(cache.ST["bytes"]/1e6),"MB",round(time.time()-t0),"s",flush=True)
    except Exception as x: n[1]+=1; print("ERR",j,repr(x)[:100],flush=True)
with ThreadPoolExecutor(par) as p: list(p.map(one,J))
print("END",n,round(cache.ST["bytes"]/1e6),"MB",round(time.time()-t0),"s")
