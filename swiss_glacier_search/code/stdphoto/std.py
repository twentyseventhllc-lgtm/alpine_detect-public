"""std.py: reads the countrywide photos (SWISSIMAGE, 1 km tiles, JPEG in a cloud-optimised TIFF) by map coordinates, over tile borders.
    read(E0,N0,E1,N1,level=0,year=None,conns=8) -> img (H,W,3 uint8), valid (bool), years (set). level 0 = 10 cm pixels as delivered, level 1 = 20 cm overview of the file. year None = newest photo of every tile, otherwise the photo of that year (a tile without it takes the nearest year)
Pixel (0,0) has its upper left corner at E0,N1; E0..N1 must be multiples of the pixel size."""
import os,sys,threading,time; S="/data/glacier_work"; O=S+"/search/stdphoto"; sys.path.insert(0,S+"/search"); sys.dont_write_bytecode=True
import numpy as np,tifffile,fastread,csv
_P={}; _LK=threading.Lock(); _T=None
def tiles():
    """(tE,tN) -> list of (year,href), newest first"""
    global _T
    if _T is None:
        d={}
        for r in csv.DictReader(open(O+"/tiles.csv")):
            if r["href"]: d.setdefault((int(r["tE"]),int(r["tN"])),[]).append((int(r["year"]),r["href"]))
        for f in ("tiles_extra.csv",):
            if os.path.exists(O+"/"+f):
                for r in csv.DictReader(open(O+"/"+f)):
                    if r["href"]: d.setdefault((int(r["tE"]),int(r["tN"])),[]).append((int(r["year"]),r["href"]))
        _T={k:sorted(set(v),reverse=True) for k,v in d.items()}
    return _T
def href(tE,tN,year=None):
    v=tiles().get((tE,tN))
    if not v: return None,None
    return v[0] if year is None else min(v,key=lambda q:(abs(q[0]-year),-q[0]))
def page(u):
    q=_P.get(u)
    if q is None:
        for k in range(5):
            try:
                t=tifffile.TiffFile(fastread.Remote(u)); p=[x for x in t.pages if not int(x.subfiletype)&4][:3]; m=[x for x in t.pages if int(x.subfiletype)&4][:3]
                for x in p+m: x.dataoffsets; x.databytecounts; x.decode
                q=(t,p,m); break
            except Exception:
                if k==4: raise
                time.sleep(1.*2**k)
        with _LK:
            if len(_P)>60: _P.pop(next(iter(_P)))
            _P[u]=q
    return q
def read(E0,N0,E1,N1,level=0,year=None,conns=8):
    r=.1*2**level; W,H=int(round((E1-E0)/r)),int(round((N1-N0)/r)); A=np.zeros((H,W,3),np.uint8); V=np.zeros((H,W),bool); Y=set(); n=int(round(1000/r))
    for tE in range(int(np.floor(E0/1000)),int(np.ceil(E1/1000))):
        for tN in range(int(np.floor(N0/1000)),int(np.ceil(N1/1000))):
            y,u=href(tE,tN,year)
            if u is None: continue
            t,p,m=page(u); c0,r0=int(round((E0-tE*1000)/r)),int(round(((tN+1)*1000-N1)/r)); x0,x1,y0,y1=max(0,-c0),min(W,n-c0),max(0,-r0),min(H,n-r0)
            if x1<=x0 or y1<=y0: continue
            for k in range(4):                                                  # a read can fail or bring broken blocks: tried again with a fresh header
                try:
                    a=fastread.window(u,p[level],r0+y0,c0+x0,y1-y0,x1-x0,conns); mk=fastread.window(u,m[level],r0+y0,c0+x0,y1-y0,x1-x0,conns)[...,0]>0 if m else None; break
                except Exception:
                    if k==3: raise
                    time.sleep(1.5*2**k)
                    with _LK: _P.pop(u,None)
                    t,p,m=page(u)
            A[y0:y1,x0:x1]=a; V[y0:y1,x0:x1]=True if mk is None else mk; Y.add(y)
    import cv2; k=max(3,int(round(6/r))|1); ke=np.ones((k,k),np.uint8)                # places without a photo: large areas that are quite black or pure white without any grain (dark shade and bright snow are no holes)
    for w in ((A.max(2)<=4)&V,A.min(2)==255):
        if w.mean()>.0005: V&=~(cv2.dilate(cv2.morphologyEx(w.astype(np.uint8),cv2.MORPH_OPEN,ke),np.ones((5,5),np.uint8))>0)
    return A,V,Y
