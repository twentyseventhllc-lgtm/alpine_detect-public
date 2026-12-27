"""yr.py OUT.jpg SIZE_M PX "E,N[,name]" ... [Y0=2015] [Y1=2026] [all=1] [strong=1]: every place in all years, ORIGINAL files only (GDAL, no painted tests). One row per place, one tile per year (all=1: every flight). Label = day hour + r(gb)/n(rgb) + pixel in cm"""
import sys,json,numpy as np,cv2,rasterio; from rasterio.windows import from_bounds; from shapely.geometry import shape,Point; from pyproj import Transformer; from concurrent.futures import ThreadPoolExecutor as TP
O=dict(a.split("=") for a in sys.argv[4:] if "=" in a); P=[a for a in sys.argv[4:] if "=" not in a]; S,PX=float(sys.argv[2]),int(sys.argv[3]); Y0,Y1=int(O.get("Y0",2015)),int(O.get("Y1",2026)); ALL,ST=O.get("all")=="1",O.get("strong")=="1"; T=Transformer.from_crs(2056,4326,always_xy=True)
K=[k for k in json.load(open("/data/glacier_work/search/kry_all.json")) if k["id"].startswith("kry-") and Y0<=int(k["id"][4:8])<=Y1]
for k in K: k["_b"]=shape(k["geometry"]).buffer(.004).bounds if k.get("geometry") else None
def read(k,kind,E,N,h):
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="4",GDAL_HTTP_RETRY_DELAY="1"), rasterio.open("/vsicurl/"+k[kind]) as d:
        if not (d.bounds.left<E<d.bounds.right and d.bounds.bottom<N<d.bounds.top): return None
        i=[1,2,3] if kind=="rgb" or k["id"][4:8]=="2026" else [2,3,4]; x=d.read(i,window=from_bounds(E-h,N-h,E+h,N+h,d.transform),boundless=True,fill_value=0).astype(np.float32); r=d.res[0]
    if (x.min(0)>0).mean()<.6 or x[:,x.shape[1]//2,x.shape[2]//2].min()<=0: return None
    return x.transpose(1,2,0),r
def tile(x,r,kind='rgb'):
    ok=x.min(2)>0; med=np.median(x[ok],0); g=med.mean(); y=x*(112/g)
    if ST: z=x/np.maximum(med,1e-3)*112; y=x.mean(2,keepdims=True)*(112/g)+(z-z.mean(2,keepdims=True))*2.4
    elif med.max()/max(med.min(),1)>1.25: w=.92 if kind=='nrgb' else .6; y=x/np.maximum(med,1e-3)*112*w+y*(1-w)
    return cv2.resize(np.clip(y,0,255).astype(np.uint8),(PX,PX),interpolation=cv2.INTER_AREA if x.shape[0]>PX else cv2.INTER_CUBIC)[...,::-1].copy()
def row(p):
    q=p.split(","); E,N=float(q[0]),float(q[1]); lon,lat=T.transform(E,N); C=[k for k in K if k["_b"] and k["_b"][0]<=lon<=k["_b"][2] and k["_b"][1]<=lat<=k["_b"][3]]; J=[(k,kind) for k in C for kind in ("rgb","nrgb") if k.get(kind)]
    def go(j):
        try: a=read(j[0],j[1],E,N,S/2)
        except Exception as e: return None
        return None if a is None else (j[0]["id"][4:17],j[1],a[1],a[0])
    with TP(8) as t: R=[r for r in t.map(go,J) if r]
    R.sort(key=lambda r:(r[0],r[1]!="rgb")); 
    if not ALL:
        B={}
        for r in R:
            y=r[0][:4]
            if y not in B or (r[2]<B[y][2]-.01): B[y]=r
        R=[B[y] for y in sorted(B)]
    out=[]
    for d,kind,r,x in R:
        t=tile(x,r,kind); cv2.putText(t,f"{d[2:]} {kind[0]}{round(r*100)}",(3,12),0,.4,(0,255,255),1,cv2.LINE_AA); u=1 if S<=12 else 5; cv2.line(t,(PX-6-int(PX/S*u),PX-5),(PX-6,PX-5),(255,0,255),2); out.append(cv2.copyMakeBorder(t,0,3,0,3,cv2.BORDER_CONSTANT))
    if not out: return None
    nm=(q[2]+" " if len(q)>2 else "")+f"{E:.1f}/{N:.1f}"; print(nm,[r[0]+r[1][0] for r in R]); return nm,out
W=max(1,int(O.get("cols",0)) or 10); L=[]
for p in P:
    a=row(p)
    if a is None: print("no picture",p); continue
    nm,out=a
    for i in range(0,len(out),W):
        b=np.full((17,W*(PX+3),3),235,np.uint8); cv2.putText(b,nm+f"   {S:.0f} m",(4,13),0,.45,(0,0,0),1,cv2.LINE_AA); z=out[i:i+W]; z+=[np.zeros_like(out[0])]*(W-len(z)); L.append(np.vstack([b,np.hstack(z)]))
im=np.vstack(L); cv2.imwrite(sys.argv[1],im,[1,90]); print(sys.argv[1],im.shape)
