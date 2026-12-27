"""measures the red person-like thing from the original file: outline, length, parts, colours, infrared, shadow direction"""
import json,os,numpy as np,cv2; os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR"); import rasterio; from rasterio.windows import from_bounds
q=[k for k in json.load(open("../kry_all.json")) if "2024-08-23t10290000" in k["id"]][0]; E,N,h=2642871.1,1111515.2,3
with rasterio.open("/vsicurl/"+q["nrgb"]) as d: x=d.read(window=from_bounds(E-h,N-h,E+h,N+h,d.transform)).astype(np.float32); r=d.res[0]; t=d.window_transform(from_bounds(E-h,N-h,E+h,N+h,d.transform)); print(d.dtypes[0],r,x.shape,"corner",t.c,t.f)
np.set_printoptions(linewidth=250); g=[np.median(c) for c in x]; print("ground NIR,R,G,B",g)
c=x.shape[1]//2; a=slice(c-13,c+13); b=slice(c-14,c+12)
for n,i in (("R/ground %",1),("G/ground %",2),("B/ground %",3),("NIR/ground %",0)):
    print(n); print((x[i][a,b]/g[i]*100).round().astype(int))
