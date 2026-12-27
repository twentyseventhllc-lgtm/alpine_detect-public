"""stones2.py E N FLIGHTID HALF : colour of ALL dark things on even shaded snow in a big window of one original photo; where does the thing at E N stand among them?"""
import sys,json,os,numpy as np,cv2; os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",GDAL_HTTP_MULTIRANGE="YES"); import rasterio; from rasterio.windows import from_bounds
E,N,f,h=float(sys.argv[1]),float(sys.argv[2]),sys.argv[3],float(sys.argv[4]); J=json.load(open("/data/glacier_work/search/kry_all.json")); q=[k for k in J if f in k["id"] and k.get("rgb")][0]
with rasterio.open("/vsicurl/"+q["rgb"]) as d: a=d.read([1,2,3],window=from_bounds(E-h,N-h,E+h,N+h,d.transform),boundless=True,fill_value=0).astype(np.float32).transpose(1,2,0); r=abs(d.transform.a)
v=a.max(2)>3; bg=np.dstack([cv2.medianBlur(np.clip(a[...,c],0,255).astype(np.uint8),81) for c in range(3)]).astype(np.float32); s=cv2.GaussianBlur(a,(0,0),1.0); L=np.log((s+2)/(bg+2)); m=L.mean(2); shade=(bg[...,0]/(bg[...,2]+1)<.72)&(bg.mean(2)>60)&(bg.mean(2)<150)
M=((m<-.12)&v&shade).astype(np.uint8); n,lab,st,ce=cv2.connectedComponentsWithStats(M,connectivity=8); R=[]
for i in range(1,n):
    A=st[i,4]*r*r
    if A<.15 or A>8: continue
    x0,y0,w,hh=st[i,:4]; p=lab[y0:y0+hh,x0:x0+w]==i; ll=L[y0:y0+hh,x0:x0+w]; mm=m[y0:y0+hh,x0:x0+w]; k=p&(mm<=np.percentile(mm[p],50)); l=ll[k].mean(0); c=ce[i]; R.append((np.hypot(c[0]*r-h,c[1]*r-h),E-h+c[0]*r,N+h-c[1]*r,A,mm[p].min(),l[0]-l[1],l[2]-l[1],k.sum()))
R=np.array(sorted(R)); print(q["id"],"things",len(R),"shaded snow share",round(float(shade.mean()),2)); t=R[0]; print("thing itself:",np.round(t,3))
for lo,hi in ((-.3,-.12),(-.6,-.3),(-2,-.6)):
    g=R[1:][(R[1:,4]>lo)&(R[1:,4]<=hi)]
    if len(g): print(f"darkness {lo}..{hi}: n {len(g)}  R-G mean {g[:,5].mean():.3f} sd {g[:,5].std():.3f}  B-G {g[:,6].mean():.3f} sd {g[:,6].std():.3f}  share redder than the thing {np.mean(g[:,5]>=t[5]):.2f}")
big=R[R[:,3]>.6]; print("larger ones:"); print(np.round(big[:25],2))
