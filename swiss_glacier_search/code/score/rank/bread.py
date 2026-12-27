"""bread.py: read() like fastread.read (same pixels), but keeps the last blocks of the photo files, so that things that lie close together need each block only once. Every calling thread uses one connection."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,threading; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,fastread; from collections import OrderedDict
C=OrderedDict(); L=threading.Lock(); BUSY={}; MAXB=int(os.environ.get("BREAD_BLOCKS","90")); stat=dict(get=0,hit=0,bytes=0)
def block(u,pg,k,tag):
    key=(u,tag,k)
    while True:
        with L:
            if key in C: C.move_to_end(key); stat["hit"]+=1; return C[key]
            e=BUSY.get(key)
            if e is None: BUSY[key]=e=threading.Event(); mine=True
            else: mine=False
        if not mine: e.wait(120); continue
        try:
            o,n=pg.dataoffsets[k],pg.databytecounts[k]; a=None
            if n:
                b=fastread.rng(u,o,n); seg=(pg.decode(b,k,jpegtables=pg.jpegtables) if pg.jpegtables is not None else pg.decode(b,k)); a=seg[0]
                if a is not None: a=np.asarray(a); a=a.reshape(seg[2]) if a.shape!=tuple(seg[2]) else a; a=a[0] if a.ndim==4 else a
            with L:
                C[key]=a; stat["get"]+=1; stat["bytes"]+=n
                while len(C)>MAXB: C.popitem(last=False)
            return a
        finally:
            with L: BUSY.pop(key,None)
            e.set()
def window(u,pg,r0,c0,h,w,tag):
    H,W=pg.shape[:2]; S_=pg.samplesperpixel; assert not (int(pg.planarconfig)==2 and S_>1); tl,tw=(pg.tilelength,pg.tilewidth) if pg.is_tiled else (pg.rowsperstrip,W); nx=(W+tw-1)//tw; out=np.zeros((h,w,S_),pg.dtype); y0,y1,x0,x1=max(0,r0),min(H,r0+h),max(0,c0),min(W,c0+w)
    if y1<=y0 or x1<=x0: return out
    for j in range(y0//tl,(y1-1)//tl+1):
        for i in range(x0//tw,(x1-1)//tw+1):
            a=block(u,pg,j*nx+i,tag)
            if a is None: continue
            yy,xx=j*tl,i*tw; a0,a1,b0,b1=max(yy,y0),min(yy+a.shape[0],y1),max(xx,x0),min(xx+a.shape[1],x1)
            if a1>a0 and b1>b0: out[a0-r0:a1-r0,b0-c0:b1-c0]=a[a0-yy:a1-yy,b0-xx:b1-xx].reshape(a1-a0,b1-b0,-1)
    return out
PL=threading.Lock()
def read(address,E0,N0,E1,N1):
    with PL: t,p,m,res,X,Y,nd=fastread.page(address)
    c0,c1=int(np.floor((E0-X)/res)),int(np.ceil((E1-X)/res)); r0,r1=int(np.floor((Y-N1)/res)),int(np.ceil((Y-N0)/res)); a=window(address,p,r0,c0,r1-r0,c1-c0,"p")
    if nd is not None: v=a[...,0]!=nd
    else:
        v=np.ones(a.shape[:2],bool) if m is None else window(address,m,r0,c0,r1-r0,c1-c0,"m")[...,0]>0; v&=a.max(2)>0
        yy=np.arange(r0,r1); xx=np.arange(c0,c1); v[(yy<0)|(yy>=p.shape[0])]=False; v[:,(xx<0)|(xx>=p.shape[1])]=False
    return dict(img=a,valid=v,res=res,E0=X+c0*res,N1=Y-r0*res)
