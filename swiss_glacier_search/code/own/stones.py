"""stones.py E N FLIGHT [HALF=40] [K=3.5] : all dark things on even snow round a place, from the ORIGINAL file: size, length, colour against the snow (log ratios); the nearest one to E N is the thing asked about"""
import sys,json,os,numpy as np,cv2; os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",GDAL_HTTP_MULTIRANGE="YES"); import rasterio; from rasterio.windows import from_bounds
E,N,f=float(sys.argv[1]),float(sys.argv[2]),sys.argv[3]; kv=dict(a.split("=") for a in sys.argv[4:]); h=float(kv.get("HALF",40)); K=float(kv.get("K",3.5))
J=json.load(open("/data/glacier_work/search/kry_all.json")); from rasterio.warp import transform
def inside(k):
    try:
        with rasterio.open("/vsicurl/"+k["rgb"]) as d: b=d.bounds; return b.left<E<b.right and b.bottom<N<b.top
    except Exception: return False
q=[k for k in J if f in k["id"] and k.get("rgb")]; q=[k for k in q if inside(k)][0]
with rasterio.open("/vsicurl/"+q["rgb"]) as d: a=d.read([1,2,3],window=from_bounds(E-h,N-h,E+h,N+h,d.transform)).astype(np.float32).transpose(1,2,0); r=abs(d.transform.a)
if a.max()>255: a/=257
v=a.max(2)>3; bg=np.dstack([cv2.medianBlur(np.clip(a[...,c],0,255).astype(np.uint8),51) for c in range(3)]).astype(np.float32); s=cv2.GaussianBlur(a,(0,0),1.0); L=np.log((s+2)/(bg+2)); m=L.mean(2); sd=1.4826*np.median(np.abs(m-np.median(m))); M=((m<-K*sd)&v).astype(np.uint8); n,lab,st,ce=cv2.connectedComponentsWithStats(M,connectivity=8); R=[]
for i in range(1,n):
    if st[i,4]*r*r<.04: continue
    p=lab==i; ys,xs=np.nonzero(p); (cx,cy),(w0,h0),an=cv2.minAreaRect(np.stack([xs,ys],1).astype(np.float32)); x,y=E-h+(xs.mean()+.5)*r,N+h-(ys.mean()+.5)*r; core=m[p]<=np.percentile(m[p],40); l=L[p][core].mean(0); R.append((np.hypot(x-E,y-N),x,y,st[i,4]*r*r,max(w0,h0)*r+r,min(w0,h0)*r+r,*l,l[0]-l[1],l[2]-l[1]))
R.sort(); print(q["id"],"pixel",r,"noise",round(float(sd),3),"dark things",len(R)); print("  dist      E         N       m2   long  wide  logR  logG  logB  R-G   B-G")
for t in R[:26]: print("%6.1f %.1f %.1f %5.2f %5.2f %5.2f %5.2f %5.2f %5.2f %5.2f %5.2f"%t)
