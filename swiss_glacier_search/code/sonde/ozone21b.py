import sys; sys.path.insert(0,"."); from see import *
E,N=2672995.,1165440.; f="kry-2021-08-20t10210000"
d=fastread.read(K[f]["rgb"],E-230,N-230,E+230,N+230,conns=8); v=d["valid"]; a=d["img"][...,:3].astype(np.float32); r=d["res"]; print("median colour",np.median(a[v],0),"share of pixels at 255:",round(float((a[v].max(1)>=254).mean()),3))
g=cv2.GaussianBlur(a,(0,0),.7); m=cv2.blur(cv2.medianBlur(d["img"][...,:3].copy(),5).astype(np.float32),(31,31)); D=g-m; s=np.sqrt((D**2).sum(2)); s[~v]=0; Y0,X0=np.mgrid[0:s.shape[0],0:s.shape[1]]; ee=d["E0"]+(X0+.5)*r; nn=d["N1"]-(Y0+.5)*r; dist=np.hypot(ee-E,nn-N); s[dist>225]=0; s[(ee>2673130)&(nn>1165600)]=0
p=(s==cv2.dilate(s,np.ones((21,21))))&(s>0); Y,X=np.nonzero(p); o=np.argsort(-s[Y,X])[:16]; T=[]
print("noise: median strength of local peaks",round(float(np.median(s[Y,X])),1),"99.9 %",round(float(np.percentile(s[Y,X],99.9)),1),"count",len(Y))
for i in o:
    y,x=Y[i],X[i]; print(round(float(s[y,x]),1),"at",round(float(ee[y,x]),1),round(float(nn[y,x]),1),"colour",a[y,x].astype(int).tolist(),"diff",D[y,x].round(0).astype(int).tolist(),"from expected landing",round(float(dist[y,x])),"m")
    T.append(crop("2021-08-20t102",float(ee[y,x]),float(nn[y,x]),8,260,f"{s[y,x]:.0f} {dist[y,x]:.0f} m",cross=True))
cv2.imwrite("pic/ozone21b.jpg",np.vstack([np.hstack(T[i:i+4]) for i in range(0,16,4)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
