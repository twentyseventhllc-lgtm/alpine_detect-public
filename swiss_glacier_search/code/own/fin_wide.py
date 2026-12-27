import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,rasterio; from rasterio.windows import from_bounds; from nirsweep3 import K; from icenow import on
k="kry-2025-09-18t11020000"; E,N=2654826.5,1155272.1; url=K[k]["rgb"]
import os; os.environ.setdefault("GDAL_DISABLE_READDIR_ON_OPEN","EMPTY_DIR")
def rd(s,px):
    with rasterio.open("/vsicurl/"+url) as r: a=r.read([1,2,3],window=from_bounds(E-s/2,N-s/2,E+s/2,N+s/2,r.transform),out_shape=(3,px,px),boundless=True,fill_value=0,resampling=rasterio.enums.Resampling.average)
    return np.moveaxis(a,0,-1).copy()
A=[]
for s,b in ((1600,200),(300,50)):
    a=rd(s,700); cv2.circle(a,(350,350),10,(255,0,255),2); p=700/s; q=(int(350+55.1*p),int(350+245.3*p)); cv2.circle(a,q,10,(0,255,255),2) if q[1]<700 else None; cv2.line(a,(12,688),(12+int(b*p),688),(255,255,0),3); cv2.putText(a,"%d m"%b,(18+int(b*p),692),0,.5,(255,255,0),1,cv2.LINE_AA); A.append(a)
cv2.imwrite(S+"/search/own/fin_wide.jpg",np.hstack(A)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
g=[d for d in range(0,100) if on(np.array([E]),np.array([N]),-d)[0]] if False else None
# distance to the edge of today's ice
for a in range(0,360,30):
    d=next((x for x in range(0,2500,10) if not on(np.array([E+x*np.sin(np.radians(a))]),np.array([N+x*np.cos(np.radians(a))]),0)[0]),None); print("direction %3d: ice edge after %s m"%(a,d))
