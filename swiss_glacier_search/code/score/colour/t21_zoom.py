import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]
import numpy as np,cv2; from nirsweep3 import K,bands; import fastread; from colscan import to_rgb
from icemask import name
T=[]
def show(E,N,fid,kind,sizes=(30,10,5)):
    d=fastread.read(K[fid][kind],E-16,N-16,E+16,N+16,conns=4); v=d["valid"]; r=d["res"]
    if v.mean()<.4: print(fid,kind,"no picture"); return
    x=to_rgb(d["img"],bands(fid,kind)); med=np.maximum(np.median(x[v],0),.02); A=[]
    for size in sizes: s=330/size; M=np.float32([[r*s,0,(d["E0"]-(E-size/2))*s],[0,r*s,((N+size/2)-d["N1"])*s]]); M[:,2]+=.5*r*s-.5; A.append((np.clip(cv2.warpAffine((x/med*.42).astype(np.float32),M,(330,330),flags=cv2.INTER_CUBIC),0,1)*255).astype(np.uint8))
    t=np.ascontiguousarray(np.hstack(A)); cv2.putText(t,f"{fid} {kind} {E:.0f} {N:.0f}",(6,16),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1,cv2.LINE_AA); T.append(t); print(fid,kind,E,N,"glacier",name(E,N))
for a in ((2657857.98,1158018.10,"kry-2025-09-18t10160000","rgb"),(2657857.98,1158018.10,"kry-2025-09-18t10160000","nrgb"),(2608929.76,1138910.64,"kry-2024-08-22t08130000","rgb"),(2717568.72,1206655.02,"kry-2026-08-13t08222100","nrgb")): show(*a)
cv2.imwrite(S+"/search/score/colour/look/zoom.jpg",np.vstack(T)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
