"""shadow test on the red thing of 18 Sept 2025, and how tall it is from its shadow"""
import sys, datetime as dt; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/tools/shadow"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read
from strips import sun
from shadowtest import examine, picture
E,N=2654826.45,1155271.85; utc="2025-09-18T11:02:00Z"
f=[f for f in items(E-200,N-200,E+200,N+200) if f["id"].startswith("kry-2025-09-18t1102")][0]; d=read(f["rgb"],E-15,N-15,E+15,N+15); img=d["img"][...,:3].copy(); res=d["res"]; X=lambda e,n:((e-d["E0"])/res-.5,(d["N1"]-n)/res-.5)
el,az=sun(E,N,dt.datetime(2025,9,18,11,2)); b=(az+180)%360; sl=-np.degrees(np.arctan(-(-0.094*np.sin(np.radians(b))+(-0.118)*np.cos(np.radians(b)))))   # ground from the 3D points: dz/dE=-0.094, dz/dN=-0.118 ; slope along the shadow, positive = rising
print("sun",round(el,1),"shadows towards",round(b,1),"ground along the shadow direction: rises by",round(sl,1),"deg (negative = falls away)")
x,y=X(E,N); r=examine(img,res,x,y,E,N,utc=utc,slope=sl,sigma_slope=2.,ignore=~d["valid"],xy_error=.3); m=r["measure"]
print(r["verdict"],"|",r["reason"]); print({k:(round(float(v),2) if isinstance(v,(int,float,np.floating)) else v) for k,v in m.items() if not hasattr(v,"shape")})
cv2.imwrite(S+"/search/look/ua25_shadow.jpg",picture(img,res,m,r)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
# own measurement: darkness along the shadow direction from the centre of the red part
g=img.astype(np.float32).mean(2); u=np.array([np.sin(np.radians(b)),-np.cos(np.radians(b))]); p=np.array([-u[1],u[0]]); red=img[...,0].astype(np.float32)-img[...,1]
ys,xs=np.mgrid[int(y)-12:int(y)+13,int(x)-12:int(x)+13]; w=np.clip(red[ys,xs]-12,0,None); cx,cy=(xs*w).sum()/w.sum(),(ys*w).sum()/w.sum(); print("centre of the red part: E",round(d["E0"]+(cx+.5)*res,2),"N",round(d["N1"]-(cy+.5)*res,2),"; red pixels (R-G>12):",int((red[ys,xs]>12).sum()),"=",round(float((red[ys,xs]>12).sum())*res*res,2),"m2")
ring=np.median(g[int(cy)-40:int(cy)+40,int(cx)-40:int(cx)+40]); print("brightness of the ice around",round(float(ring)),"; along the shadow direction (m from the centre: brightness across 0.3 m):")
for s in np.arange(-.6,1.75,.1):
    v=[cv2.getRectSubPix(g,(1,1),(float(cx+(u[0]*s+p[0]*t)/res),float(cy+(u[1]*s+p[1]*t)/res)))[0,0] for t in (-.15,-.05,.05,.15)]; print(f"{s:5.1f} {np.mean(v):6.1f}", "#"*int(np.mean(v)/4))
