"""orig.py OUT.jpg "E,N,flight[,name]" ...: original file only (GDAL, no painted tests): natural 3 m | strong 3 m | natural 8 m | natural 30 m ; two places per row"""
import sys,json,numpy as np,cv2,rasterio; from rasterio.windows import from_bounds; from concurrent.futures import ThreadPoolExecutor
K={k["id"]:k for k in json.load(open("/data/glacier_work/search/kry_all.json"))}; Z=300
def one(a):
    p=a.split(","); E,N=float(p[0]),float(p[1]); fl=p[2]; h=16; C=[K[fl]] if fl in K else [v for i,v in K.items() if i.startswith("kry-"+fl)]; best=None   # every flight that fits and both files; the first with a full picture there wins, infrared first (2024 on)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="4",GDAL_HTTP_RETRY_DELAY="1"):
        for kind in (("nrgb","rgb") if fl.replace("kry-","")[:4]>="2024" else ("rgb",)):
            for k in C:
                if not k.get(kind): continue
                with rasterio.open("/vsicurl/"+k[kind]) as d:
                    if not (d.bounds.left<E<d.bounds.right and d.bounds.bottom<N<d.bounds.top): continue
                    x=d.read(window=from_bounds(E-h,N-h,E+h,N+h,d.transform),boundless=True,fill_value=0).astype(np.float32); r=d.res[0]
                v=float((x[:3].min(0)>0).mean())
                if best is None or v>best[0]+.05: best=(v,x,r,k,kind)
                if v>.98: break
            if best and best[0]>.98: break
    v,x,r,k,kind=best
    if kind=="nrgb": x=x[[1,2,3]]/256 if k["id"][4:8]!="2026" else x[:3]
    x=x.transpose(1,2,0)+3; c=x.shape[0]//2; q=int(4/r); g=np.median(x[c-q:c+q,c-q:c+q].reshape(-1,3),0); 
    if kind=="nrgb" and k["id"][4:8]!="2026": x=x*(g.mean()/g); g[:]=g.mean()
    def cut(y,z): s=Z/z; M=np.float32([[r*s,0,-(h-z/2)*s+.5*r*s-.5],[0,r*s,-(h-z/2)*s+.5*r*s-.5]]); return np.clip(cv2.warpAffine(y,M,(Z,Z),flags=cv2.INTER_AREA if r*s<1 else cv2.INTER_CUBIC),0,255).astype(np.uint8).copy()
    nat=x*(118./g.mean()); y=np.log(x/g); l=y.mean(2,keepdims=True); st=np.exp(np.clip(l*1.25,-1.6,1.1)+np.clip((y-l)*2.8,-1.2,1.2))*105; T=[cut(nat,3),cut(st,3),cut(nat,8),cut(nat,30)]
    for t,z in zip(T,(3,3,8,30)): u=1 if z<9 else 5; cv2.line(t,(Z-8-int(Z/z*u),Z-8),(Z-8,Z-8),(255,0,255),2); cv2.putText(t,f"{u} m",(Z-34,Z-13),0,.36,(255,0,255),1,cv2.LINE_AA)
    H=np.hstack(T); b=np.full((19,H.shape[1],3),235,np.uint8); cv2.putText(b,f"{p[3] if len(p)>3 else ''} {E:.1f}/{N:.1f} {k['id'][4:17]} {kind}",(4,14),0,.45,(0,0,0),1,cv2.LINE_AA); return np.vstack([b,H])
def safe(a):
    try: return one(a)
    except Exception as e: print(a,repr(e)[:120]); return np.full((Z+19,4*Z,3),200,np.uint8)
with ThreadPoolExecutor(5) as p: R=list(p.map(safe,sys.argv[2:]))
if len(R)%2: R.append(np.full_like(R[0],255))
im=np.vstack([np.hstack([R[i],np.zeros((R[i].shape[0],4,3),np.uint8),R[i+1]]) for i in range(0,len(R),2)]); cv2.imwrite(sys.argv[1],im[...,::-1],[1,88]); print(sys.argv[1],im.shape)
