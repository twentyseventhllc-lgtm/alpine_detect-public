"""big1.py OUT.jpg SIZE_M PX "E,N,flight" ...: original file, natural and strong, large; several photos of a place side by side"""
import sys,json,numpy as np,cv2,rasterio; from rasterio.windows import from_bounds; from concurrent.futures import ThreadPoolExecutor
K={k["id"]:k for k in json.load(open("/data/glacier_work/search/kry_all.json"))}; z=float(sys.argv[2]); Z=int(sys.argv[3])
def one(a):
    p=a.split(","); E,N=float(p[0]),float(p[1]); C=[v for i,v in K.items() if i.startswith("kry-"+p[2])]; best=None
    for k in C:
        kind="nrgb" if k.get("nrgb") and k["id"][4:8]>="2024" else "rgb"; h=z/2+3
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="4",GDAL_HTTP_RETRY_DELAY="1"), rasterio.open("/vsicurl/"+k[kind]) as d:
            b=d.bounds
            if not (b.left<E<b.right and b.bottom<N<b.top): continue
            x=d.read(window=from_bounds(E-h,N-h,E+h,N+h,d.transform),boundless=True,fill_value=0).astype(np.float32); r=d.res[0]
        if best is None or (x.max(0)>0).mean()>best[3]: best=(x,r,k,(x.max(0)>0).mean(),kind)
    x,r,k,_,kind=best
    if kind=="nrgb": x=x[[1,2,3]]/256 if k["id"][4:8]!="2026" else x[:3]
    x=x.transpose(1,2,0)+3; g=np.median(x[x.max(2)>4],0)
    if kind=="nrgb" and k["id"][4:8]!="2026": x=x*(g.mean()/g); g=np.full(3,g.mean())
    h=z/2+3; s=Z/z; M=np.float32([[r*s,0,-(h-z/2)*s+.5*r*s-.5],[0,r*s,-(h-z/2)*s+.5*r*s-.5]]); cut=lambda y: np.clip(cv2.warpAffine(y,M,(Z,Z),flags=cv2.INTER_AREA if r*s<1 else cv2.INTER_CUBIC),0,255).astype(np.uint8).copy()
    y=np.log(x/g); l=y.mean(2,keepdims=True); T=[cut(x*(118./g.mean())),cut(np.exp(np.clip(l*1.1,-1.6,1.1)+np.clip((y-l)*2.4,-1.2,1.2))*108)]
    for t in T:
        cv2.line(t,(Z-8-int(s),Z-8),(Z-8,Z-8),(255,0,255),2); cv2.line(t,(Z//2,0),(Z//2,8),(255,0,255),1); cv2.line(t,(0,Z//2),(8,Z//2),(255,0,255),1)
    cv2.putText(T[0],f"{k['id'][4:17]} {E:.1f}/{N:.1f}",(6,18),0,.5,(255,255,0),1,cv2.LINE_AA); return np.vstack(T)
with ThreadPoolExecutor(4) as p: R=list(p.map(one,sys.argv[4:]))
im=np.hstack([np.pad(t,((0,0),(0,3),(0,0))) for t in R]); cv2.imwrite(sys.argv[1],im[...,::-1],[1,90]); print(sys.argv[1],im.shape)
