"""is the yellow-brown stuff beside the red thing the same as the small rusty stones scattered in the ice around? colour against the ice around, 2024 and 2025"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2, pandas as pd
from kry import items, read
def spots(fid,k,E,N,h,lo=1.12):
    f=[f for f in items(E-60,N-60,E+60,N+60) if f["id"].startswith(fid)][0]; d=read(f[k],E-h,N-h,E+h,N+h); x=d["img"].astype(np.float32); r=d["res"]
    if x.shape[2]==4: nir,x=x[...,0],x[...,1:]
    else: nir=None
    x=cv2.GaussianBlur(x,(0,0),.8); bg=np.stack([cv2.medianBlur(cv2.resize(x[...,c],None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA),5) for c in range(3)],-1); bg=cv2.resize(cv2.GaussianBlur(bg,(0,0),6),(x.shape[1],x.shape[0])); q=x/bg; c=q[...,0]/q[...,2]; n0=None
    if nir is not None: nir=cv2.GaussianBlur(nir,(0,0),.8); n0=nir/x[...,0]; n0=n0/np.median(n0)
    b=(c>lo).astype(np.uint8); n,lb,st,ce=cv2.connectedComponentsWithStats(b,8); R=[]
    for i in range(1,n):
        a=st[i,4]*r*r
        if a<.05: continue
        m=lb==i; R.append(dict(E=round(d["E0"]+(ce[i,0]+.5)*r,1),N=round(d["N1"]-(ce[i,1]+.5)*r,1),area=round(a,2),light=q[m].mean(),R_G=(q[...,0]/q[...,1])[m].mean(),G_B=(q[...,1]/q[...,2])[m].mean(),R_B=c[m].mean(),NIR_R=n0[m].mean() if n0 is not None else np.nan))
    return pd.DataFrame(R).sort_values("area",ascending=False)
t=spots("kry-2025-09-18t1102","nrgb",2654826.5,1155271.0,40,1.18); print("2025 infrared file,",len(t),"yellow or red spots within 40 m"); print(t.head(28).round(2).to_string(index=False))
t=spots("kry-2024-08-22t0842","rgb",2654809.7,1155254.6,40,1.10); print("2024,",len(t),"spots"); print(t.head(22).round(2).to_string(index=False))
