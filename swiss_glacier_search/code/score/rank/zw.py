"""zw.py SECONDS [threads]: for every line of final.pkl (things of the sheets, real and painted alike) the wide window (33 m, 20 cm pixels) -> zw/SHEET_INDEX.npz. Real and painted things go through the same steps; for painted ones the change made by the painting is added at half size."""
from bread import *
import json,time,cv2,pandas as pd; from concurrent.futures import ThreadPoolExecutor; sys.path[:0]=[S+"/search/score/rank",S+"/search/score/paint"]
from pb import ovpage; from load_painted import get as pget
O=S+"/search/score/rank/"; K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}; HW=16.6
def half(b,w=(1,7,7,1)):
    k=np.array(w,float); k/=k.sum(); h,wd=b.shape[0]//2,b.shape[1]//2; p=np.pad(b.astype(float),((1,1),(1,1),(0,0)),mode="edge"); y=sum(k[i]*p[i:i+2*h:2] for i in range(4)); return sum(k[i]*y[:,i:i+2*wd:2] for i in range(4))
PL2=threading.Lock()
def wide(fl,E,N):
    u=K[fl]["nrgb"]
    with PL2: q,X,Y,r=ovpage(u,1)
    c0,r0=int(np.floor((E-HW-X)/r)),int(np.floor((Y-N-HW)/r)); n=int(round(2*HW/r))+1; a=window(u,q,r0,c0,n,n,"o1"); return a,X+c0*r,Y-r0*r,r
def job(t):
    f=f"{O}zw/{t.sheet:03d}_{t.idx:02d}.npz"
    if os.path.exists(f) or time.time()-t0>lim: return 0
    try:
        a,E0,N1,r=wide(t.flight,t.E,t.N); a=a.astype(np.float32); v=a.max(2)>0
        if t.pid>=0:
            d=pget(int(t.pid),int(t.pv)); s=int(round((d["E0"]-E0)/d["res"]))%2; z=int(round((N1-d["N1"])/d["res"]))%2; D=d["img"].astype(np.float32)-d["orig"].astype(np.float32); D=D[(2-z)%2:,(2-s)%2:]; e0=d["E0"]+((2-s)%2)*d["res"]; n1=d["N1"]-((2-z)%2)*d["res"]; D=D[:D.shape[0]//2*2,:D.shape[1]//2*2]; h=half(D); c=int(round((e0-E0)/r)); w=int(round((N1-n1)/r)); y0,x0=max(0,w),max(0,c); y1,x1=min(a.shape[0],w+h.shape[0]),min(a.shape[1],c+h.shape[1]); a[y0:y1,x0:x1]+=h[y0-w:y1-w,x0-c:x1-c]
        a=np.clip(np.round(a),0,65535).astype(np.uint16); np.savez_compressed(f[:-4]+".tmp.npz",b=a,v=v,dx=E0-t.E,dy=N1-t.N,r=r); os.replace(f[:-4]+".tmp.npz",f); return 1
    except Exception as x: print("ERR",t.sheet,t.idx,repr(x)[:120],flush=True); return 0
if __name__=="__main__":
    lim=float(sys.argv[1]); th=int(sys.argv[2]) if len(sys.argv)>2 else 8; t0=time.time(); os.makedirs(O+"zw",exist_ok=True); F=pd.read_pickle(O+"final.pkl"); F["by"]=np.floor(F.N/102.4); F["bx"]=np.floor(F.E/102.4); F=F.sort_values(["flight","by","bx"]); print(len(F),"things",flush=True)
    with ThreadPoolExecutor(th) as p: n=sum(p.map(job,list(F.itertuples())))
    print("new",n,"; there",sum(f.endswith(".npz") and ".tmp" not in f for f in os.listdir(O+"zw")),"blocks",stat["get"],round(stat["bytes"]/1e9,2),"GB",round(time.time()-t0),"s",flush=True)
