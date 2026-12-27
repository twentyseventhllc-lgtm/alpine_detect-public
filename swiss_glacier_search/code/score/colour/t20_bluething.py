import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]
import numpy as np,cv2; from nirsweep3 import K,bands; import fastread; from colscan import to_rgb
E,N=2717568.72,1206655.02; T=[]
def show(fid,kind,sizes=(40,12,4)):
    d=fastread.read(K[fid][kind],E-21,N-21,E+21,N+21,conns=4); v=d["valid"]; r=d["res"]
    if v.mean()<.5: print(fid,kind,"no picture"); return
    b=bands(fid,kind); x=to_rgb(d["img"],b); med=np.maximum(np.median(x[v],0),.02); L=[(x/med*.42,s) for s in sizes]
    if b!="RGB": y=d["img"].astype(np.float32)[...,[0,1,2] if b=="NRGB" else [3,0,1]]; m=np.maximum(np.median(y[v],0),1); L.append((np.clip(y/m*.25,0,1)**.62,4))
    A=[]
    for p,size in L: s=300/size; M=np.float32([[r*s,0,(d["E0"]-(E-size/2))*s],[0,r*s,((N+size/2)-d["N1"])*s]]); M[:,2]+=.5*r*s-.5; A.append((np.clip(cv2.warpAffine(p.astype(np.float32),M,(300,300),flags=cv2.INTER_CUBIC if r*s<8 else cv2.INTER_NEAREST),0,1)*255).astype(np.uint8))
    while len(A)<4: A.append(np.full((300,300,3),255,np.uint8))
    t=np.ascontiguousarray(np.hstack(A)); cv2.putText(t,fid+" "+kind,(6,16),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1,cv2.LINE_AA); T.append(t)
    if fid.startswith("kry-2026"): c,w=int((d["N1"]-N)/r),int((E-d["E0"])/r); print("values R,G,B,NIR round the thing:"); print(d["img"][c-3:c+4,w-4:w+5].tolist()[2:5])
for a in (("kry-2026-08-13t08222100","nrgb"),("kry-2025-09-18t09130000","rgb"),("kry-2024-08-24t08190000","rgb")): show(*a)
cv2.imwrite(S+"/search/score/colour/look/bluething.jpg",np.vstack(T)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
