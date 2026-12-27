"""is the countrywide photo of 2024 the same exposure as the glacier flight of 22 Aug 2024 09:24? compares brightness and shadows at 25 cm"""
import json,os,numpy as np,cv2; os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif"); import rasterio; from rasterio.windows import from_bounds
E,N,h=2650175.,1159123.,40; K=json.load(open("../kry_all.json")); q=[k for k in K if "2024-08-22t0924" in k["id"]][0]
rd=lambda u: (lambda d: d.read(window=from_bounds(E-h,N-h,E+h,N+h,d.transform)).astype(np.float32))(rasterio.open("/vsicurl/"+u))
a=rd(q["rgb"])[:3].transpose(1,2,0); b=rd("https://data.geo.admin.ch/ch.swisstopo.swissimage-dop10/swissimage-dop10_2024_2650-1159/swissimage-dop10_2024_2650-1159_0.1_2056.tif")[:3].transpose(1,2,0); print(a.shape,b.shape)
g=lambda x: cv2.GaussianBlur(np.log(x.mean(2)+8),(0,0),2.2); A,B=g(a),g(b); hp=lambda x: x-cv2.GaussianBlur(x,(0,0),25); A,B=hp(A),hp(B)
t=cv2.matchTemplate(B,A[60:-60,60:-60],5); _,m,_,p=cv2.minMaxLoc(t); print("best fit %.3f at shift %.1f/%.1f m"%(m,(p[0]-60)*.1,-(p[1]-60)*.1))
y=lambda x: np.clip((x[...,::-1]-np.percentile(x,1))/(np.percentile(x,99.5)-np.percentile(x,1))*235,0,255).astype(np.uint8); s=slice(250,550); c=lambda x: cv2.resize(y(x)[s,s],(760,760),interpolation=cv2.INTER_CUBIC); cv2.imwrite("same.jpg",np.hstack([c(a),c(b)]))
