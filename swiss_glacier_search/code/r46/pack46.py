"""pack46.py SECONDS [sheets|wide|zoom|all]: from work/final.pkl (one line per tile, private) the contact sheets sheets/sheet_NNN.jpg and the small zoom files zdata/NNN_II.npz.
Real and painted things go through the same lines. The zoom files hold no place, no year and no hint which tile is a control. wide = first the 33 m views (needs the network, kept in work/wide by place, so they can be fetched before the order of the tiles is fixed)."""
from draw46 import *; from fetch46 import get,enc,dec,png,K,bands,stat; import threading; from bread import window as bwin; import fastread
from concurrent.futures import ThreadPoolExecutor; import painted46 as PT
HW=16.6; _O={}; PL2=threading.Lock()
def ovpage(u,lev=1):
    if (u,lev) not in _O:
        t,p,m,res,X,Y,nd=fastread.page(u); L=[q for q in t.pages if int(q.subfiletype)==1 and q.samplesperpixel==p.samplesperpixel]; q=L[lev-1]; q.dataoffsets; q.databytecounts; q.decode; _O[(u,lev)]=(q,X,Y,res*p.shape[1]/q.shape[1])
    return _O[(u,lev)]
def half(b,w=(1,7,7,1)):
    k=np.array(w,float); k/=k.sum(); h,wd=b.shape[0]//2,b.shape[1]//2; p=np.pad(b.astype(float),((1,1),(1,1),(0,0)),mode="edge"); y=sum(k[i]*p[i:i+2*h:2] for i in range(4)); return sum(k[i]*y[:,i:i+2*wd:2] for i in range(4))
def wide(t):
    """33 m round the thing (middle on a 1 m grid) in 20 cm pixels, from the half size copy in the photo file; for a painted thing the change made by the painting is added at half size"""
    u=K[t.flight][t.file]; b=bands(t.flight,t.file)
    with PL2: q,X,Y,r=ovpage(u,1); k=1
    if r<.15:
        with PL2: q,X,Y,r=ovpage(u,2)
    c0,r0=int(np.floor((np.floor(t.E)+.5-HW-X)/r)),int(np.floor((Y-np.floor(t.N)-.5-HW)/r)); n=int(round(2*HW/r))+1; a=bwin(u,q,r0,c0,n,n,"o%d"%round(r*100)); E0,N1=X+c0*r,Y-r0*r; v=a.max(2)>0
    if t.pid>=0:
        d=PT.get(int(t.pid),int(t.pv),raw=True); s=int(round((d["E0"]-E0)/d["res"]))%2; z=int(round((N1-d["N1"])/d["res"]))%2; D=d["img"].astype(np.float32)-d["orig"].astype(np.float32); D=D[(2-z)%2:,(2-s)%2:]; e0=d["E0"]+((2-s)%2)*d["res"]; n1=d["N1"]-((2-z)%2)*d["res"]; D=D[:D.shape[0]//2*2,:D.shape[1]//2*2]; h=half(D); c=int(round((e0-E0)/r)); w=int(round((N1-n1)/r)); y0,x0=max(0,w),max(0,c); y1,x1=min(a.shape[0],w+h.shape[0]),min(a.shape[1],c+h.shape[1]); f=a.astype(np.float32); f[y0:y1,x0:x1]+=h[y0-w:y1-w,x0-c:x1-c]; a=np.clip(np.round(f),0,np.iinfo(a.dtype).max).astype(a.dtype)
    x,nb=std(a,b); d=dict(img=x,valid=v,res=r,E0=E0,N1=N1,bands=nb,y8=b=="RGBN"); x=rgb01(d); m=np.maximum(np.median(x[v],0),.004) if v.any() else np.ones(3); c=tone(x/m*105.); c[~v]=0; return np.clip(np.round(c),0,255).astype(np.uint8),np.array([r,E0,N1])
def wname(t): return f"{W}wide/{t.flight}_{t.file}_{int(np.floor(t.E))}_{int(np.floor(t.N))}"+(f"_p{int(t.pid)}_{int(t.pv)}" if t.pid>=0 else "")+".npz"
def zname(t): return f"{OUTD}zdata/{t.sheet:03d}_{t.idx:02d}.npz"
def window(t): return get(t.flight,t.file,t.E,t.N) if t.pid<0 else PT.get(int(t.pid),int(t.pv))
def small(d,t):
    """5.8 m round the thing, ready to show, in the pixels of the photo"""
    c,q=looks(d,t.E,t.N); g=lambda a: crop(dict(img=np.clip(np.round(a),0,255).astype(np.uint8),valid=d["valid"],res=d["res"],E0=d["E0"],N1=d["N1"]),t.E,t.N,2.9); a,b=g(c),g(q); return a["img"],b["img"],np.array([a["res"],a["E0"]-t.E,a["N1"]-t.N])
INFO="area length width NIR R G B nir_r top".split()
def main(lim,what,th=6):
    t0=time.time(); F=pd.read_pickle(FINAL); [os.makedirs(q,exist_ok=True) for q in (W+"wide",OUTD+"sheets",OUTD+"zdata")]; n=m=w=0
    if what in("wide","all"):
        G=F.copy(); G["by"]=np.floor(G.N/102.4); G["bx"]=np.floor(G.E/102.4); G=G.sort_values(["flight","file","by","bx"]); G=[t for t in G.itertuples() if not os.path.exists(wname(t))]
        def job(t):
            if time.time()-t0>lim: return 0
            try: a,g=wide(t); np.savez(wname(t)[:-4]+".tmp.npz",w=png(a),gw=g); os.replace(wname(t)[:-4]+".tmp.npz",wname(t)); return 1
            except Exception as x: print("ERR",t.flight,t.E,t.N,repr(x)[:150],flush=True); return 0
        with ThreadPoolExecutor(th) as p: w=sum(p.map(job,G))
        print("wide views new",w,"of",len(G),round(stat["bytes"]/1e9,2),"GB",round(time.time()-t0),"s",flush=True)
    if what!="wide":
        for s,g in F.groupby("sheet"):
            if time.time()-t0>lim: print("time limit at sheet",s); break
            f=f"{OUTD}sheets/sheet_{s:03d}.jpg"; g=g.sort_values("idx"); need=what in("sheets","all") and not os.path.exists(f); T=[]
            for t in g.itertuples():
                nz=what in("zoom","all") and not os.path.exists(zname(t)) and os.path.exists(wname(t))
                if not (need or nz): continue
                d=window(t)
                if need: T.append(tile(d,t.E,t.N,str(t.idx)))
                if nz: a,b,g5=small(d,t); z=np.load(wname(t)); np.savez(zname(t)[:-4]+".tmp.npz",a=png(a),b=png(b),g=g5,w=z["w"],gw=z["gw"]-np.array([0.,t.E,t.N]),ir=np.array(d["bands"]=="NRGB"),info=np.array([getattr(t,k) for k in INFO],np.float32)); os.replace(zname(t)[:-4]+".tmp.npz",zname(t)); m+=1
            if need: sheet(T,f); n+=1
        print("sheets new",n,"zoom files new",m,round(time.time()-t0,1),"s; sheets",len(glob.glob(OUTD+"sheets/sheet_*.jpg")),"of",F.sheet.nunique(),"zoom files",len(glob.glob(OUTD+"zdata/*_??.npz")),"of",len(F))
if __name__=="__main__": main(float(sys.argv[1]),sys.argv[2] if len(sys.argv)>2 else "all",int(sys.argv[3]) if len(sys.argv)>3 else 6)
