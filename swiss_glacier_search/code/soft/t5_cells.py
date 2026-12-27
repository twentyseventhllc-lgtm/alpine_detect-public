"""t5_cells.py YEAR N: random ice cells: brightness, share of deep shade, spots per km2 by pass, seconds"""
import sys,time; from sweep4 import *; import pandas as pd,fastread; from nirsweep3 import jobs,K,bands; from icenow import on
y=sys.argv[1]; C=jobs(y,"ir","nrgb"); L=sorted(C); r=np.random.default_rng(int(sys.argv[3]) if len(sys.argv)>3 else 11); t0=time.time(); A=[]
for i in r.permutation(len(L)):
    if len(A)>=int(sys.argv[2]) or time.time()-t0>75: break
    e,n=L[i]
    for fid,kind in C[(e,n)]:
        t=time.time(); d=fastread.read(K[fid][kind],e-6,n-6,e+206,n+206,conns=4); a=time.time()-t; km=d["valid"].mean()*.04
        if km>.01: break
    else: continue
    b=bands(fid,kind); t=time.time(); T=infra(d,b,fid,e,n); s=time.time()-t; x=d["img"][...,[3,0,1,2]]*257. if b=="RGBN" else d["img"].astype(np.float32); V=((x[...,1]+x[...,2])/2)[d["valid"]]/70000; q=(x[...,0]/np.maximum((x[...,1]+x[...,2])/2,1))[d["valid"]]; ice=on(T.E.values.astype(float),T.N.values.astype(float),0) if len(T) else np.zeros(0,bool)
    A.append((e,n,fid[4:16],b,round(km,3),*np.quantile(V,[.05,.5,.95]).round(2),round(float(np.median(q)),2),round((V<.16).mean(),2),*[int((T.pas==p).sum()) for p in (1,2,3)],int(ice.sum()),round(a,1),round(s,2)))
A=pd.DataFrame(A,columns="e n flight bands km2 V5 V50 V95 q dark p1 p2 p3 onice read scan".split()); print(A.to_string(index=False)); print(y,"per km2:",(A[["p1","p2","p3","onice"]].sum()/A.km2.sum()).round(0).to_dict(),"seconds read",A["read"].mean().round(1),"scan",A["scan"].mean().round(2))
