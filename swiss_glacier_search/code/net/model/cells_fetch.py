"""cells_fetch.py SECONDS N_PER_YEAR [which=any|train|test] [years=2018,...] : whole 200 m cells (+ 6 m margin) of the plain pictures, first flight of S/search/net/data/cells_YEAR.csv, for hard examples (train) and for counting false things (test).
-> cells/YEAR_E_N.jpg (quality 95, 212 x 212 m, exactly 2120 x 2120 pixels of 10 cm) and one line in cells/index.csv (year,E,N,flight,valid share,km2 of the list,file size,seconds).   Can be started again: goes on where it stopped."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,json,time,glob; S="/data/glacier_work"; ME=S+"/search/net/model"; sys.path[:0]=[ME,S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd; cv2.setNumThreads(1); import fastread; from concurrent.futures import ThreadPoolExecutor
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}; os.makedirs(ME+"/cells",exist_ok=True); IDX=ME+"/cells/index.csv"
def grab(f,e,n,conns=6,m=6.):
    """window of 212 x 212 m as exactly 2120 x 2120 pixels of 10 cm, or None when there is (almost) no picture"""
    d=fastread.read(K[f]["rgb"],e-m,n-m,e+200+m,n+200+m,conns=conns); a,v,r=d["img"][...,:3],d["valid"],d["res"]; n0=int(round((200+2*m)/.1))
    if v.mean()<.02: return None,0.
    dx,dy=(d["E0"]-(e-m))/.1,((n+200+m)-d["N1"])/.1; s=r/.1
    if abs(s-1)<.005: x0,y0=int(round(dx)),int(round(dy)); A=np.zeros((n0,n0,3),np.uint8); V=np.zeros((n0,n0),bool); h=min(n0-max(y0,0),a.shape[0]-max(-y0,0)); w=min(n0-max(x0,0),a.shape[1]-max(-x0,0)); A[max(y0,0):max(y0,0)+h,max(x0,0):max(x0,0)+w]=a[max(-y0,0):max(-y0,0)+h,max(-x0,0):max(-x0,0)+w]; V[max(y0,0):max(y0,0)+h,max(x0,0):max(x0,0)+w]=v[max(-y0,0):max(-y0,0)+h,max(-x0,0):max(-x0,0)+w]
    else: M=np.float32([[s,0,dx+.5*s-.5],[0,s,dy+.5*s-.5]]); A=cv2.warpAffine(a,M,(n0,n0),flags=cv2.INTER_AREA if s<1 else cv2.INTER_LINEAR); V=cv2.warpAffine(v.astype(np.uint8),M,(n0,n0),flags=cv2.INTER_NEAREST)>0
    A[~V]=0; return A,float(V.mean())
def one(j):
    y,e,n,f,km=j; t=time.time(); fn=f"{ME}/cells/{y}_{e}_{n}.jpg"
    try: A,v=grab(f,e,n)
    except Exception as x: return j,None,repr(x)[:100]
    if A is None: return j,(y,e,n,f,0.,km,0,round(time.time()-t,1)),""
    b=cv2.imencode(".jpg",A[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,95])[1].tobytes(); open(fn,"wb").write(b); return j,(y,e,n,f,round(v,3),km,len(b),round(time.time()-t,1)),""
if __name__=="__main__":
    lim,N=float(sys.argv[1]),int(sys.argv[2]); opt=dict(a.split("=") for a in sys.argv[3:]); t0=time.time(); which=opt.get("which","any"); have=set()
    if os.path.exists(IDX): q=pd.read_csv(IDX); have={(int(a),int(b),int(c)) for a,b,c in zip(q.year,q.E,q.N)}
    J=[]
    for y in opt.get("years","2018,2019,2020,2021,2022,2023,2024").split(","):
        f=f"{S}/search/net/data/cells_{y}.csv"
        if not os.path.exists(f): continue
        T=pd.read_csv(f); T=T[(T.res1<=.12)&(T.c1>.5)&(T.km2>(.008 if which!="test" else .0))]
        if which!="any": from split import side; T=T[[side(a,b)==which for a,b in zip(T.E,T.N)]]
        T=T.sample(frac=1,random_state=int(y)+int(opt.get("seed",0))).head(N); J+=[(i,int(y),int(a),int(b),c,k) for i,(a,b,c,k) in enumerate(zip(T.E,T.N,T.f1,T.km2))]
    J=[j[1:] for j in sorted(J) if (j[1],j[2],j[3]) not in have]; print(len(J),"cells to read",flush=True); n=bad=0; W=int(opt.get("par",2)); by=0
    with ThreadPoolExecutor(W) as p:
        for i in range(0,len(J),W*4):
            if time.time()-t0>lim: print("time limit"); break
            for j,r,err in p.map(one,J[i:i+W*4]):
                if r is None: bad+=1; print("ERR",j[:4],err,flush=True); continue
                n+=1; by+=r[6]; h=not os.path.exists(IDX); open(IDX,"a").write(("year,E,N,flight,valid,km2,bytes,sec\n" if h else "")+",".join(map(str,r))+"\n")
            if (i//(W*4))%4==0: print(n,"cells",bad,"errors",round(by/1e6),"MB",round(time.time()-t0),"s",flush=True)
    print("END",n,"cells",bad,"errors",round(by/1e6),"MB",round(time.time()-t0),"s")
