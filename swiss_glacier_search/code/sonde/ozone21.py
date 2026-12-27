import sys; sys.path.insert(0,"."); from see import *
E,N=2672997.,1165480.; R=[]
R.append(crop("2021-08-20t102",E,N,420,900,"20 Aug 2021, 420 m, ozone sonde R3651885",marks=[(2672993,1165372,"last heard, about 300 m up"),(2672995,1165440,"expected landing")]))
cv2.imwrite("pic/ozone21.jpg",R[0][...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
for f in [k for k in K if k.startswith("kry-2021-08-20t102") and K[k]["rgb"]]:
    d=fastread.read(K[f]["rgb"],E-260,N-260,E+260,N+260,conns=8); v=d["valid"]; print(f,"valid",round(float(v.mean()),3),"res",d["res"])
    if v.mean()<.2: continue
    a=d["img"][...,:3].astype(np.float32); r=d["res"]; g=cv2.GaussianBlur(a,(0,0),.7); med=cv2.blur(a,(41,41)); q=(g[...,0]/np.maximum(g[...,1],1))/(med[...,0]/np.maximum(med[...,1],1)); q[~v]=0; q[cv2.erode(v.astype(np.uint8),np.ones((9,9)))==0]=0
    p=(q==cv2.dilate(q,np.ones((15,15))))&(q>1.08); Y,X=np.nonzero(p); L=sorted([(round(float(q[y,x]),2),round(d["E0"]+(x+.5)*r,1),round(d["N1"]-(y+.5)*r,1),a[y,x].astype(int).tolist()) for y,x in zip(Y,X)],reverse=True); print("reddest places (red/green against surroundings):"); [print("  ",l) for l in L[:12]]
