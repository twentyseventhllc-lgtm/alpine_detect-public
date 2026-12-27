import sys,datetime as dt,time; sys.path.insert(0,"/data/glacier_work/search/sonde"); sys.dont_write_bytecode=True
from concurrent.futures import ProcessPoolExecutor,as_completed
from gfs import one
def job(a):
    try: return a,one(*a)
    except Exception as x: return a,None
if __name__=="__main__":
    a,b,W=dt.date.fromisoformat(sys.argv[1]),dt.date.fromisoformat(sys.argv[2]),int(sys.argv[3]); J=[]
    while a<=b: J+=[(a.strftime("%Y%m%d"),"00"),(a.strftime("%Y%m%d"),"12")]; a+=dt.timedelta(1)
    t=time.time(); bad=[]
    with ProcessPoolExecutor(W) as p:
        for n,z in enumerate(as_completed([p.submit(job,j) for j in J])):
            k,f=z.result(); bad+=[] if f else [k]
            if n%60==0: print(n,"of",len(J),round(time.time()-t),"s",flush=True)
    print("done",len(J),"missing",bad,round(time.time()-t),"s")
