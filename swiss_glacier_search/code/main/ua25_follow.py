"""the same ice as the red thing of 18 Sept 2025, in the years before (motion measured)"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read
from kscan import rgb8
L=[("kry-2025-09-18t1102",2654826.5,1155271.9),("kry-2024-08-22t0842",2654809.7,1155255.6),("kry-2024-08-30t1003",2654809.7,1155255.6),("kry-2023-08-22t0911",2654791.5,1155238.5),("kry-2023-08-23t1106",2654791.5,1155238.5),("kry-2022-08-23t1057",2654770.0,1155218.0),("kry-2022-07-16t0945",2654767.5,1155216.0),("kry-2021-08-20t1039",2654746.0,1155195.0)]
P=[]; H=15.
for fid,E,N in L:
    f=[f for f in items(E-100,N-100,E+100,N+100) if f["id"].startswith(fid)]
    if not f: print(fid,"missing"); continue
    f=f[0]; k="rgb" if f["rgb"] else "nrgb"; d=read(f[k],E-60,N-60,E+60,N+60); im=rgb8(f,d) if d["img"].dtype!=np.uint8 else d["img"][...,:3]; r=d["res"]; v=d["valid"]
    lab=cv2.cvtColor(im.astype(np.float32)/255,cv2.COLOR_RGB2LAB); g=lab-cv2.medianBlur((cv2.GaussianBlur(lab,(0,0),6/ max(r/.1,1))).astype(np.float32),5)
    a,b=g[...,1],g[...,2]; c=np.where((a>8)&v,a,0); n,lb,st,ce=cv2.connectedComponentsWithStats((c>0).astype(np.uint8),8); Q=[]
    for i in range(1,n):
        if st[i,4]*r*r<.03: continue
        m=lb==i; x,y=ce[i]; Q.append((float(a[m].max()),float(st[i,4]*r*r),d["E0"]+(x+.5)*r,d["N1"]-(y+.5)*r,float(lab[m][:,0].mean()),float(lab[m][:,1].mean()),float(lab[m][:,2].mean())))
    Q.sort(reverse=True); print(fid,"res",r,"valid",round(float(v.mean()),2),"red blobs within 60 m:",[(round(q[0],1),round(q[1],2),round(q[2],1),round(q[3],1),[round(z) for z in q[4:]]) for q in Q[:5]])
    x0=int((E-H-d["E0"])/r); y0=int((d["N1"]-N-H)/r); w=int(2*H/r); q=cv2.resize(im[y0:y0+w,x0:x0+w],(700,700),interpolation=cv2.INTER_CUBIC); q=np.clip((q.astype(np.float32)-np.percentile(q,1))*230/(np.percentile(q,99.7)-np.percentile(q,1)),0,255).astype(np.uint8); u=700/(2*H)
    for s in ((0,350,60,350),(640,350,700,350),(350,0,350,60),(350,640,350,700)): cv2.line(q,s[:2],s[2:],(255,0,255),1)
    cv2.rectangle(q,(0,0),(430,24),(255,255,255),-1); cv2.putText(q,f"{fid[4:]} {E:.0f}/{N:.0f} 30 m",(4,17),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1,cv2.LINE_AA); cv2.line(q,(20,680),(20+int(5*u),680),(255,255,0),3); cv2.putText(q,"5 m",(30+int(5*u),685),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1,cv2.LINE_AA); P.append(q)
while len(P)%4: P.append(np.full((700,700,3),255,np.uint8))
cv2.imwrite(S+"/search/look/ua25_follow.jpg",np.vstack([np.hstack(P[i:i+4]) for i in range(0,len(P),4)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,91])
