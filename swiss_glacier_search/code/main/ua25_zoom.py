"""red thing 2025 and patch 2024, very large"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read
from kscan import rgb8
def cut(fid,k,E,N,size,mode="colour",px=800,interp=cv2.INTER_CUBIC,label=""):
    f=[f for f in items(E-60,N-60,E+60,N+60) if f["id"].startswith(fid)][0]; d=read(f[k],E-size/2-1,N-size/2-1,E+size/2+1,N+size/2+1); x=d["img"].astype(np.float32); r=d["res"]
    y=x[...,:3] if x.shape[2]==3 else x[...,[1,2,3]] if mode=="colour" else x[...,[0,1,2]]
    if mode=="ratio": q=x[...,0]/((x[...,1]+x[...,2])/2); q=q/np.median(q); y=cv2.applyColorMap((np.clip((q-.6)/2.,0,1)*255).astype(np.uint8),cv2.COLORMAP_INFERNO)[...,::-1].astype(np.float32)
    else:
        lo,hi=np.percentile(y,.5,axis=(0,1)),np.percentile(y,99.7,axis=(0,1)); w=np.median(y,axis=(0,1)); y=(y-lo.min()*0-lo*.8)/(hi-lo*.8)*255
    s=px/size; M=np.float32([[r*s,0,(d["E0"]-(E-size/2))*s],[0,r*s,((N+size/2)-d["N1"])*s]]); M[:,2]+=.5*r*s-.5; a=cv2.warpAffine(np.clip(y,0,255).astype(np.uint8),M,(px,px),flags=interp)
    t=f"{fid[4:]} {k} {mode} {size:g} m {label}"; cv2.rectangle(a,(0,0),(9*len(t)+8,22),(255,255,255),-1); cv2.putText(a,t,(4,16),cv2.FONT_HERSHEY_SIMPLEX,.48,(0,0,0),1,cv2.LINE_AA); b=1 if size>=3 else .5; cv2.line(a,(12,px-14),(12+int(b*s),px-14),(255,255,0),3); cv2.putText(a,f"{b} m",(20+int(b*s),px-10),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1,cv2.LINE_AA); return a
if __name__=="__main__":
    E,N=2654826.4,1155271.6
    A=[cut("kry-2025-09-18t1102","rgb",E,N,4),cut("kry-2025-09-18t1102","nrgb",E,N,4),cut("kry-2025-09-18t1102","nrgb",E,N,4,"infrared"),
       cut("kry-2025-09-18t1102","rgb",E-.3,N-1.2,8),cut("kry-2025-09-18t1102","nrgb",E-.3,N-1.2,8,"infrared"),cut("kry-2025-09-18t1102","nrgb",E-.3,N-1.2,8,"ratio"),
       cut("kry-2024-08-22t0842","rgb",2654808.0,1155252.8,4,label="patch"),cut("kry-2024-08-22t0842","rgb",2654808.0,1155253.5,8,label="patch"),cut("kry-2024-08-22t0842","rgb",2654809.5,1155255.5,20,label="patch + where the red thing was to come")]
    cv2.imwrite(S+"/search/look/ua25_zoom.jpg",np.vstack([np.hstack(A[i:i+3]) for i in range(0,9,3)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
