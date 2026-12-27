"""fastread.py: like kry.read (same result, pixel for pixel), but fetches the blocks of a photo file side by side instead of one after the other.
    read(address, E0, N0, E1, N1, conns=12) -> dict(img, valid, res, E0, N1)"""
import sys, os, io, threading, time; sys.dont_write_bytecode=True
import numpy as np, requests, tifffile
from concurrent.futures import ThreadPoolExecutor
os.environ.setdefault("REQUESTS_CA_BUNDLE","/root/.ccr/ca-bundle.crt"); _L=threading.local(); _P={}; _POOL=None; _LOCK=threading.Lock()
def ses():
    if not hasattr(_L,"s"): _L.s=requests.Session(); _L.s.mount("https://",requests.adapters.HTTPAdapter(pool_connections=2,pool_maxsize=2))
    return _L.s
def rng(u,a,n,tries=6):
    for t in range(tries):
        try:
            r=ses().get(u,headers={"Range":f"bytes={a}-{a+n-1}"},timeout=60)
            if r.status_code==206 and len(r.content)==n: return r.content
            if r.status_code==206 and len(r.content)<n and t==0: last=r.content; return last      # end of file
            err=f"HTTP {r.status_code}, {len(r.content)} of {n} bytes"
        except requests.RequestException as x: err=type(x).__name__
        time.sleep(.6*2**t)
    raise IOError("range failed: "+err)
class Remote(io.RawIOBase):
    """file-like view for tifffile; reads the header in 256 KB pieces that are kept"""
    B=262144
    def __init__(s,u): s.u=u; s.p=0; s.c={}; s.n=int(ses().head(u,timeout=60,allow_redirects=True).headers["Content-Length"])
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def read(s,n=-1):
        if n<0: n=s.n-s.p
        n=min(n,s.n-s.p); out=b""; p=s.p
        while n>0:
            k=p//s.B
            if k not in s.c: s.c[k]=rng(s.u,k*s.B,min(s.B,s.n-k*s.B))
            q=s.c[k][p-k*s.B:][:n]; out+=q; p+=len(q); n-=len(q)
        s.p=p; return out
    def readinto(s,b): d=s.read(len(b)); b[:len(d)]=d; return len(d)
def page(u):
    if u not in _P:
        t=tifffile.TiffFile(Remote(u)); p=t.pages[0]; m=None
        for q in t.pages[1:4]:                                                # the mask of the picture, when there is one, has the full size
            if q.shape[:2]==p.shape[:2] and int(q.subfiletype)&4: m=q
        g=p.tags; sc=g["ModelPixelScaleTag"].value; tp=g["ModelTiepointTag"].value; nd=g["GDAL_NODATA"].value if "GDAL_NODATA" in g else None
        for x in (p,m):
            if x is not None: x.dataoffsets; x.databytecounts; x.decode
        _P[u]=(t,p,m,sc[0],tp[3]-tp[0]*sc[0],tp[4]+tp[1]*sc[1],None if nd is None else float(str(nd).strip("\x00 ")))
    return _P[u]
def pool(n):
    global _POOL
    with _LOCK:
        if _POOL is None: _POOL=ThreadPoolExecutor(n)
    return _POOL
def window(u,pg,r0,c0,h,w,conns):
    """pixels r0..r0+h, c0..c0+w of one page (outside = 0)"""
    H,W=pg.shape[:2]; S=pg.samplesperpixel; sep=int(pg.planarconfig)==2 and S>1; tl,tw=(pg.tilelength,pg.tilewidth) if pg.is_tiled else (pg.rowsperstrip,W); nx,ny=(W+tw-1)//tw,(H+tl-1)//tl
    out=np.zeros((h,w,S),pg.dtype); y0,y1,x0,x1=max(0,r0),min(H,r0+h),max(0,c0),min(W,c0+w)
    if y1<=y0 or x1<=x0: return out
    I=[(s*nx*ny if sep else 0)+j*nx+i for s in range(S if sep else 1) for j in range(y0//tl,(y1-1)//tl+1) for i in range(x0//tw,(x1-1)//tw+1)]
    off,cnt=pg.dataoffsets,pg.databytecounts; T=sorted((off[k],cnt[k],k) for k in I if cnt[k]); R=[]                                     # neighbouring blocks in one request
    for o,n,k in T:
        if R and o-(R[-1][0]+R[-1][1])<=65536 and o+n-R[-1][0]<=2_500_000: R[-1][1]=o+n-R[-1][0]; R[-1][2].append((o,n,k))
        else: R.append([o,n,[(o,n,k)]])
    def job(z):
        a=rng(u,z[0],z[1])
        for o,n,k in z[2]:
            seg,idx,shp=pg.decode(a[o-z[0]:o-z[0]+n],k,jpegtables=pg.jpegtables) if pg.jpegtables is not None else pg.decode(a[o-z[0]:o-z[0]+n],k)
            if seg is None: continue
            s,yy,xx=idx[0] if len(idx)>2 else 0, idx[-3] if len(idx)>=3 else idx[0], idx[-2] if len(idx)>=3 else idx[1]
            kk=k%(nx*ny) if sep else k; yy,xx=(kk//nx)*tl,(kk%nx)*tw; seg=np.asarray(seg); seg=seg.reshape(shp) if seg.shape!=tuple(shp) else seg; seg=seg[0] if seg.ndim==4 else seg
            b=np.s_[k//(nx*ny):k//(nx*ny)+1] if sep else np.s_[:]; a0,a1,b0,b1=max(yy,y0),min(yy+seg.shape[0],y1),max(xx,x0),min(xx+seg.shape[1],x1)
            if a1>a0 and b1>b0: out[a0-r0:a1-r0,b0-c0:b1-c0,b]=seg[a0-yy:a1-yy,b0-xx:b1-xx].reshape(a1-a0,b1-b0,-1)
    if len(R)==1: job(R[0])
    else: list(pool(conns).map(job,R))
    return out
def read(address,E0,N0,E1,N1,conns=12):
    t,p,m,res,X,Y,nd=page(address); c0,c1=int(np.floor((E0-X)/res)),int(np.ceil((E1-X)/res)); r0,r1=int(np.floor((Y-N1)/res)),int(np.ceil((Y-N0)/res))
    a=window(address,p,r0,c0,r1-r0,c1-c0,conns)
    if nd is not None: v=a[...,0]!=nd
    else:
        v=np.ones(a.shape[:2],bool) if m is None else window(address,m,r0,c0,r1-r0,c1-c0,conns)[...,0]>0; v&=a.max(2)>0
        yy=np.arange(r0,r1); xx=np.arange(c0,c1); v[(yy<0)|(yy>=p.shape[0])]=False; v[:,(xx<0)|(xx>=p.shape[1])]=False
    return dict(img=a,valid=v,res=res,E0=X+c0*res,N1=Y-r0*res)
