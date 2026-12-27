import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,fastread; from nirsweep3 import K; from colscan import to_rgb; from concurrent.futures import ThreadPoolExecutor
F=["kry-2025-09-18t11020000","kry-2025-09-18t11100000","kry-2025-09-18t11180000"]
L=[(2654826.5,1155271.9),(2658486.2,1154092.3),(2658487.1,1154076.8),(2658495.5,1154073.5),(2658488.4,1154033.3),(2656997.5,1155965.9)]
def one(c):
    e,n=c
    for k in F:
        try: d=fastread.read(K[k]["nrgb"],e-12,n-12,e+12,n+12,conns=2)
        except Exception: continue
        if d["valid"].mean()>.6: break
    else: return np.zeros((330,990,3),np.uint8)
    a=d["img"].astype(np.float32); t=to_rgb(d["img"],"NRGB").astype(np.float32); g=np.float32([.4517,.4850,.4336]); x=t/g; N=a[...,0]/17458.; comp=np.dstack([N,x[...,0],x[...,1]]); r=d["res"]; cx,cy=int((e-d["E0"])/r),int((d["N1"]-n)/r); P=[]
    for z,h,lo,hi in ((x,int(12/r)-2,.2,2.),(x,int(3/r),.25,1.8),(comp,int(3/r),.2,2.3)):
        c0=z[max(0,cy-h):cy+h,max(0,cx-h):cx+h]; P.append(cv2.resize((np.clip((c0-lo)/(hi-lo),0,1)**.8*255).astype(np.uint8),(330,330),interpolation=cv2.INTER_CUBIC))
    im=np.hstack(P); cv2.putText(im,"%.0f %.0f %s | 24 m, 6 m, infrared 6 m"%(e,n,k[14:18]),(5,15),0,.45,(255,255,0),1,cv2.LINE_AA); return im
with ThreadPoolExecutor(3) as x: I=list(x.map(one,L))
cv2.imwrite(S+"/search/own/lookalikes.jpg",np.vstack([np.hstack(I[i:i+2]) for i in range(0,6,2)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,91])
