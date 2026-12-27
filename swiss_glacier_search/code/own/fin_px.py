import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,fastread; from nirsweep3 import K; from colscan import to_rgb
k="kry-2025-09-18t11020000"; E,N=2654826.5,1155272.1
d=fastread.read(K[k]["nrgb"],E-40,N-40,E+40,N+40,conns=6); np.save(S+"/search/own/fin80.npy",d["img"]); print(d["res"],d["E0"],d["N1"],d["img"].shape)
a=d["img"].astype(float); x=to_rgb(d["img"],"NRGB").astype(float); r=d["res"]; cx,cy=int((E-d["E0"])/r),int((d["N1"]-N)/r)
# white reference: brightest 1 % ice (assume .6) ; ground = median
g=np.median(a.reshape(-1,4),0); print("median raw",g,"p99 raw",np.percentile(a.reshape(-1,4),99,axis=0),"p1",np.percentile(a.reshape(-1,4),1,axis=0))
gt=np.median(x.reshape(-1,3),0); print("true rgb median",gt)
for nm,b in (("NIR",a[...,0]/g[0]),("R",x[...,0]/gt[0]),("G",x[...,1]/gt[1]),("B",x[...,2]/gt[2])):
    print(nm,"(x of ground), rows from north to south, columns west to east, 10 cm pixels"); c=b[cy-8:cy+6,cx-7:cx+9]
    for i,row in enumerate(c): print("%+.1f "%((8-i)*r)," ".join("%4.2f"%v for v in row))
