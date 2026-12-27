import sys; from sweep4 import *; import pandas as pd,fastread,cv2; from nirsweep3 import K; from icenow import on; from concurrent.futures import ThreadPoolExecutor
def pic(fid,e,n,size=40,px=560):
    d=fastread.read(K[fid]["nrgb"],e-6,n-6,e+size+6,n+size+6,conns=4); im=d["img"].astype(np.float32); T=softscan(d,e,n,e+size,n+size,fid); r=d["res"]; g=np.median(im[d["valid"]],0); s=px/size; M=np.float32([[r*s,0,(d["E0"]-e)*s],[0,r*s,((n+size)-d["N1"])*s]])
    def dr(ch): return np.clip(cv2.warpAffine(np.clip(im[...,ch]/g[ch]*105/255,0,1)**.8*255,M,(px,px),flags=cv2.INTER_AREA if s*r<1 else cv2.INTER_CUBIC),0,255).astype(np.uint8).copy()
    a,b=dr([1,2,3]),dr([0,1,2]); c=a.copy()
    for t in T.itertuples(): cv2.circle(c,(int((t.E-e)*s),int((n+size-t.N)*s)),6,(255,0,255) if t.pas==1 else (0,255,0),1)
    print(fid,e,n,len(T),"spots; area",T.area.median(),"nir_r",round(T.nir_r.median(),2),"z",round(T.z.median(),1),"R",round(T.R.median(),2),"NIR",round(T.NIR.median(),2),"low5",round(T.low5.mean(),2)); return np.hstack([a,b,c])
J=[("kry-2024-08-20t1",2630880,1106480),("kry-2024-08-29t0",2631680,1106480),("kry-2024-08-20t1",2629880,1106680)]; P=[]
for f,e,n in J:
    for fid in sorted(k for k in K if k.startswith(f) and K[k]["nrgb"]):
        try: P.append(pic(fid,e,n)); break
        except Exception as x: print(fid,repr(x)[:80])
cv2.imwrite(S+"/search/soft/look24.jpg",np.vstack(P)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
