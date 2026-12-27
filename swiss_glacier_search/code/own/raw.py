"""raw.py E N HALF OUT.jpg flight [flight ...]: reads the ORIGINAL file straight from data.geo.admin.ch with GDAL only (none of my own readers); rgb file and infrared file"""
import sys,json,os,numpy as np,cv2; os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",GDAL_HTTP_MULTIRANGE="YES"); import rasterio; from rasterio.windows import from_bounds
E,N,h,out=float(sys.argv[1]),float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]; K=json.load(open("/data/glacier_work/search/kry_all.json")); T=[]
for f in sys.argv[5:]:
    q=[k for k in K if f in k["id"]][0]
    for kind in ("rgb","nrgb"):
        if not q.get(kind): continue
        with rasterio.open("/vsicurl/"+q[kind]) as d:
            a=d.read(window=from_bounds(E-h,N-h,E+h,N+h,d.transform),boundless=False).astype(np.float32); print(f,kind,d.count,d.dtypes[0],a.shape,"middle pixel",a[:,a.shape[1]//2,a.shape[2]//2])
        a=a[:3] if kind=="rgb" else a[1:4]/257. if d.dtypes[0]=="uint16" else a[:3]; x=a.transpose(1,2,0)[...,::-1]; lo,hi=np.percentile(x,1),np.percentile(x,99.5); y=np.clip((x-lo)/(hi-lo)*235,0,255).astype(np.uint8); y=cv2.resize(y,(520,520),interpolation=cv2.INTER_CUBIC); cv2.putText(y,f"{f} {kind}",(6,18),0,.55,(0,0,255),1,cv2.LINE_AA); T.append(y)
cv2.imwrite(out,np.hstack(T),[1,92])
