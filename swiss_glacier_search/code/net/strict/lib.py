"""lib.py: shared helper for the strict check of things found on ordinary photos: photo windows of all flights and of the countrywide photos (kept in cache/), pictures, ground matching"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
import sys,json,math,time; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd; cv2.setNumThreads(1)
from shapely.geometry import shape,Point; from shapely.prepared import prep
from pyproj import Transformer
HERE=S+"/search/net/strict/"; PART=os.environ.get("PART",""); C=HERE+(PART+"/" if PART else ""); CACHE=HERE+"cache/"; os.makedirs(CACHE,exist_ok=True); T=Transformer.from_crs(2056,4326,always_xy=True)
K=[k for k in json.load(open(S+"/search/kry_all.json")) if (k["rgb"] or k["nrgb"]) and k["geometry"]["type"]!="Point" and k["id"][:4]!="ram-"]
for k in K: k["_p"]=None
B={k["id"]:k for k in K}; _TL=None
def flights(E,N,y0=2009,y1=2026):
    p=Point(*T.transform(E,N)); o=[]
    for k in K:
        if not y0<=int(k["day"][:4])<=y1: continue
        if k["_p"] is None: k["_b"]=shape(k["geometry"]).buffer(.0006); k["_p"]=prep(k["_b"]); k["_x"]=k["_b"].bounds
        x=k["_x"]
        if x[0]<=p.x<=x[2] and x[1]<=p.y<=x[3] and k["_p"].contains(p): o.append(k)
    return sorted(o,key=lambda k:(k["day"],k["time"]))
def tiles(E,N):
    """countrywide photos of the place: list of (year, address)"""
    global _TL
    if _TL is None: _TL=pd.read_csv(S+"/search/stdphoto/tiles.csv")
    q=_TL[(_TL.tE==int(E//1000))&(_TL.tN==int(N//1000))]; return sorted(zip(q.year,q.href))
def _png(a): return cv2.imencode(".png",a,[cv2.IMWRITE_PNG_COMPRESSION,4])[1].ravel()
def win(src,kind,E,N,half=10.,conns=3,net=True):
    """window of a photo: src = flight name or 'std2023' (countrywide, kind = address) -> dict(img,valid,res,E0,N1); infrared files come back as R,G,B,NIR (8 bit)"""
    f=f"{CACHE}{src}_{kind if src[:3]!='std' else 'rgb'}_{E:.1f}_{N:.1f}_{half:g}.npz"
    if not os.path.exists(f):
        if not net: return None
        import fastread; u=kind if src[:3]=="std" else B[src][kind]
        if u is None: return None
        d=fastread.read(u,E-half,N-half,E+half,N+half,conns=conns); a=d["img"]; r=d["res"]; v=np.asarray(d["valid"]).astype(np.uint8)
        if a.dtype==np.uint16:                      # 2024/2025: NIR,R,G,B in 16 bit, blue very weak
            x=a.astype(np.float32); m=np.maximum(np.median(x[x.max(2)>0],0) if (x.max(2)>0).any() else np.ones(4),1.); a=np.clip(x/m*[90.,90.,90.,90.],0,255).astype(np.uint8)[...,[1,2,3,0]] if a.shape[2]==4 else np.clip(x/257.,0,255).astype(np.uint8)
        if r<.075: q=r/.1; a=cv2.resize(a,None,fx=q,fy=q,interpolation=cv2.INTER_AREA); v=cv2.resize(v,(a.shape[1],a.shape[0]),interpolation=cv2.INTER_NEAREST); r=.1
        g=f[:-4]+f".{os.getpid()}_{np.random.randint(1e6)}.npz"; np.savez(g,p=_png(a),v=np.packbits(v>0),vs=np.array(v.shape),res=r,E0=d["E0"],N1=d["N1"]); os.replace(g,f)
    z=np.load(f); h,w=z["vs"]; a=cv2.imdecode(z["p"],cv2.IMREAD_UNCHANGED); v=np.unpackbits(z["v"],count=int(h*w)).reshape(h,w)>0
    return _ovl(src,dict(img=a.copy(),valid=v,res=float(z["res"]),E0=float(z["E0"]),N1=float(z["N1"])))
_OV=None
def _ovl(fid,d):
    global _OV
    if _OV is None:
        import pickle; f=HERE+"patch.pkl"; _OV=pickle.load(open(f,"rb")) if os.path.exists(f) else {}
    for q in _OV.get(fid,[]):
        if d["img"].shape[2]!=3 or abs(q["res"]-d["res"])>1e-6: continue
        c=int(round((q["E0"]-d["E0"])/d["res"])); w=int(round((d["N1"]-q["N1"])/d["res"])); D=q["D"]; h=d["img"].shape; y0,x0=max(0,w),max(0,c); y1,x1=min(h[0],w+D.shape[0]),min(h[1],c+D.shape[1])
        if y1<=y0 or x1<=x0: continue
        a=d["img"].astype(np.int32); a[y0:y1,x0:x1]+=D[y0-w:y1-w,x0-c:x1-c]; d["img"]=np.clip(a,0,255).astype(np.uint8)
    return d
def photos(E,N,half=10.,y0=2009,y1=2026,std=True,net=True,conns=3):
    """all pictures that really show the place: list of (date text, source, window)"""
    o=[]
    for k in flights(E,N,y0,y1):
        for kind in (["nrgb"] if k["nrgb"] and k["day"][:4]>="2024" else ["rgb"]):
            try: d=win(k["id"],kind,E,N,half,conns,net)
            except Exception as x: print("not read",k["id"],repr(x)[:80]); continue
            if d is None: continue
            h,w=d["valid"].shape; m=int(2/d["res"])
            if d["valid"][h//2-m:h//2+m,w//2-m:w//2+m].mean()<.8: continue
            o.append((k["id"][4:14]+" "+k["id"][15:17]+":"+k["id"][17:19],k["id"],d))
    if std:
        for y,h_ in tiles(E,N):
            if not y0<=y<=y1: continue
            try: d=win(f"std{y}",h_,E,N,half,conns,net)
            except Exception as x: print("not read std",y,repr(x)[:80]); continue
            if d is not None and d["valid"].mean()>.2: o.append((f"{y} countrywide",f"std{y}",d))
    return sorted(o,key=lambda t:t[0])
# ---------------------------------------- pictures
def ground(d,E,N,half=7.):
    x=d["img"][...,:3].astype(np.float32)+3; r=d["res"]; cx,cy=int((E-d["E0"])/r),int((d["N1"]-N)/r); q=int(half/r); a=np.s_[max(0,cy-q):max(1,cy+q),max(0,cx-q):max(1,cx+q)]; g=x[a][d["valid"][a]]; g=g if len(g)>50 else x.reshape(-1,3); return np.maximum(np.median(g,0),4.)
def _w(y,d,E,N,size,px):
    r=d["res"]; s=px/size; M=np.float32([[r*s,0,(d["E0"]-(E-size/2))*s],[0,r*s,((N+size/2)-d["N1"])*s]]); M[:,2]+=.5*r*s-.5; return np.clip(cv2.warpAffine(y.astype(np.float32),M,(px,px),flags=cv2.INTER_AREA if r*s<1 else cv2.INTER_CUBIC,borderValue=(0,0,0)),0,255).astype(np.uint8).copy()
def natural(d,E,N,size,px): m=float(ground(d,E,N,max(size/2,4)).mean()); return _w((d["img"][...,:3].astype(np.float32)+3)*(122./m),d,E,N,size,px)
def strong(d,E,N,size,px):
    y=np.log((d["img"][...,:3].astype(np.float32)+3)/ground(d,E,N)); l=y.mean(2,keepdims=True); return _w(np.clip(np.exp(np.clip(l*1.25,-1.6,1.1)+np.clip((y-l)*2.8,-1.2,1.2))*105,0,255),d,E,N,size,px)
def infra(d,E,N,size,px):
    """infrared / (red+green), ground = grey, bright = cloth or plants"""
    if d["img"].shape[2]<4: return None
    x=cv2.GaussianBlur(d["img"].astype(np.float32)+3,(0,0),.6); q=x[...,3]/x[...,:2].mean(2); q=q/max(float(np.median(q[d["valid"]])),.01); return _w(np.dstack([np.clip((q-.5)/1.8,0,1)*255]*3),d,E,N,size,px)
def label(a,t,s=.4):
    (w,h),_=cv2.getTextSize(t,0,s,1); cv2.rectangle(a,(0,0),(w+6,h+7),(255,255,255),-1); cv2.putText(a,t,(3,h+3),0,s,(0,0,0),1,cv2.LINE_AA); return a
def bar(a,size,m=1):
    p=a.shape[0]; n=int(m*p/size); cv2.line(a,(p-10-n,p-9),(p-10,p-9),(255,0,255),2); cv2.putText(a,f"{m:g} m",(p-9-n,p-14),0,.36,(255,0,255),1,cv2.LINE_AA); return a
def ticks(a,l=8):
    p=a.shape[0]; h=p//2
    for u,v in (((h,18),(h,18+l)),((h,p-l),(h,p)),((0,h),(l,h)),((p-l,h),(p,h))): cv2.line(a,u,v,(255,0,255),1)
    return a
def frame(a): return cv2.copyMakeBorder(a,1,1,1,1,cv2.BORDER_CONSTANT,value=(0,0,0))
def grid(A,n):
    A=list(A)
    while len(A)%n: A.append(np.full_like(A[0],255))
    return np.vstack([np.hstack(A[i:i+n]) for i in range(0,len(A),n)])
def save(f,a,q=88): cv2.imwrite(f,a[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,q])
def _g(d,E,N,h=8.,r=.1):
    a=cv2.cvtColor(_w(d["img"][...,:3],d,E,N,2*h,int(2*h/r)),cv2.COLOR_RGB2GRAY).astype(np.float32); a=np.log(a+6); a=a-cv2.GaussianBlur(a,(0,0),9); return a/max(a.std(),1e-3)
def match(a,b,E,N,reach=2.5):
    """how the ground of photo b lies against photo a round E,N: (dE,dN,fit) ; the place E,N of a is at E+dE,N+dN in b. The middle 1.4 m (the thing itself) is left out. fit over .35 = same ground, under .2 = changed or not comparable"""
    A,Q=cv2.GaussianBlur(_g(a,E,N),(0,0),1.5),cv2.GaussianBlur(_g(b,E,N),(0,0),1.5); m=int(reach/.1); t=A[m:-m,m:-m].copy(); M=np.ones(t.shape,np.float32); h=t.shape[0]//2; M[h-14:h+14,h-14:h+14]=0; R=cv2.matchTemplate(Q,t,cv2.TM_CCORR_NORMED,mask=M); _,v,_,p=cv2.minMaxLoc(np.nan_to_num(R)); return (p[0]-m)*.1,-(p[1]-m)*.1,float(v)
def sun(E,N,fid):
    lon,lat=T.transform(E,N); y,m,d=int(fid[4:8]),int(fid[9:11]),int(fid[12:14]); h=int(fid[15:17])+int(fid[17:19])/60.
    a=(14-m)//12; yy=y+4800-a; mm=m+12*a-3; jd=d+(153*mm+2)//5+365*yy+yy//4-yy//100+yy//400-32045+(h-12)/24.; n=jd-2451545.0
    L=math.radians((280.460+.9856474*n)%360); g=math.radians((357.528+.9856003*n)%360); lam=L+math.radians(1.915*math.sin(g)+.02*math.sin(2*g)); ep=math.radians(23.439-4e-7*n)
    dec=math.asin(math.sin(ep)*math.sin(lam)); ra=math.atan2(math.cos(ep)*math.sin(lam),math.cos(lam)); gm=(18.697374558+24.06570982441908*n)%24; H=math.radians(gm*15+lon)-ra; p=math.radians(lat)
    el=math.asin(math.sin(p)*math.sin(dec)+math.cos(p)*math.cos(dec)*math.cos(H)); az=math.atan2(-math.sin(H),math.tan(dec)*math.cos(p)-math.sin(p)*math.cos(H)); return math.degrees(az)%360,math.degrees(el)
def arrow(a,size,az,el,h=1.):
    """yellow arrow = where the shadow of a thing 1 m high falls, true length on flat ground"""
    p=a.shape[0]; L=h/math.tan(math.radians(max(el,5)))*p/size; t=math.radians(az+180); x0,y0=p*.17,p*.83; cv2.arrowedLine(a,(int(x0),int(y0)),(int(x0+L*math.sin(t)),int(y0-L*math.cos(t))),(255,255,0),2,cv2.LINE_AA,tipLength=.25); return a
def real(): return pd.read_csv(C+"list.csv")
