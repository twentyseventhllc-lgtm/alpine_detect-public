"""stones4.py E N FLIGHTID HALF [MAXAREA=6] : all dark things on bright snow in a big window of one original INFRARED photo (4 bands): size, length x width, colour and infrared against the snow around. Where does the thing at E N stand among them?"""
import sys,json,os,numpy as np,cv2; os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",GDAL_HTTP_MULTIRANGE="YES"); import rasterio; from rasterio.windows import from_bounds
E,N,f,h=float(sys.argv[1]),float(sys.argv[2]),sys.argv[3],float(sys.argv[4]); mx=float(sys.argv[5]) if len(sys.argv)>5 else 6.
J=json.load(open("/data/glacier_work/search/kry_all.json")); q=[k for k in J if f in k["id"] and k.get("nrgb")][0]
with rasterio.open("/vsicurl/"+q["nrgb"]) as d: a=d.read([1,2,3,4],window=from_bounds(E-h,N-h,E+h,N+h,d.transform),boundless=True,fill_value=0).astype(np.float32).transpose(1,2,0); r=abs(d.transform.a); ty=d.dtypes[0]
if ty=="uint8": a=a[...,[3,0,1,2]]
v=a.max(2)>0; sc=255./np.percentile(a[v],99.5); 
def bgf(x):
    s=cv2.resize(x,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA); s=cv2.medianBlur(np.clip(s*sc,0,255).astype(np.uint8),41); return cv2.resize(s.astype(np.float32),(x.shape[1],x.shape[0]),interpolation=cv2.INTER_LINEAR)/sc
bg=np.dstack([bgf(a[...,c]) for c in range(4)]); s=cv2.GaussianBlur(a,(0,0),.8); L=np.log((s+20)/(bg+20)); m=L[...,1:].mean(2); snow=(bg[...,1:].mean(2)*sc>90)&(np.abs(np.log((bg[...,1]+1)/(bg[...,3]+1))-np.log((np.median(bg[...,1][v])+1)/(np.median(bg[...,3][v])+1)))<.35)
M=((m<-.22)&v&snow).astype(np.uint8); n,lab,st,ce=cv2.connectedComponentsWithStats(M,connectivity=8); R=[]
for i in range(1,n):
    A=st[i,4]*r*r
    if A<.12 or A>mx: continue
    x0,y0,w,hh=st[i,:4]; p=lab[y0:y0+hh,x0:x0+w]==i; ll=L[y0:y0+hh,x0:x0+w]; mm=m[y0:y0+hh,x0:x0+w]; b=mm[p]; k=p&(mm>=np.percentile(b,40)) if p.sum()>20 else p   # brighter 60 % = lit top, not the shadow rim
    l=ll[p].mean(0); lt=ll[k].mean(0); c=ce[i]; ys,xs=np.nonzero(p); (cx,cy),(wa,wb),an=cv2.minAreaRect(np.float32(np.c_[xs,ys])); wa,wb=max(wa,wb)*r+r,min(wa,wb)*r+r
    R.append((np.hypot(c[0]*r-h,c[1]*r-h),E-h+c[0]*r,N+h-c[1]*r,A,wa,wb,l[1:].mean(),l[1]-l[2],l[3]-l[2],l[0]-(l[1]+l[2])/2,lt[0]-(lt[1]+lt[2])/2))
R=np.array(sorted(R)); np.save("/data/glacier_work/search/own/st4.npy",R); print(q["id"],"things",len(R),"snow share %.2f"%snow.mean()); np.set_printoptions(suppress=True,linewidth=200)
print("  dist      E          N        area  len  wid  dark   R-G   B-G  IR-RG  IR-RG(top)"); print(np.round(R[:1],2))
for lo,hi in ((.3,.8),(.8,1.6),(1.6,mx)):
    g=R[1:][(R[1:,3]>lo)&(R[1:,3]<=hi)]
    if len(g): print(f"area {lo}-{hi}: n {len(g)} | dark {g[:,6].mean():.2f}+-{g[:,6].std():.2f} | R-G {g[:,7].mean():.3f}+-{g[:,7].std():.3f} | B-G {g[:,8].mean():.3f}+-{g[:,8].std():.3f} | IR-RG {g[:,9].mean():.3f}+-{g[:,9].std():.3f} | len/wid {np.median(g[:,4]/g[:,5]):.2f} | longer than 2.6 x wide: {np.mean(g[:,4]/g[:,5]>2.6):.2f}")
g=R[1:][R[1:,3]>.45]; print("the larger ones nearest to it:"); print(np.round(g[:14],2))
