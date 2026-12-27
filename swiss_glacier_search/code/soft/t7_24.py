import sys; from sweep4 import *; import pandas as pd,fastread; from nirsweep3 import K,jobs; from icenow import on
A=[]
for f,e,n in (("kry-2024-08-29t09200000",2631600,1106400),("kry-2024-08-20t10270000",2629800,1106600),("kry-2024-08-23t10",2642800,1111400),("kry-2024-08-20t10270000",2623600,1112600)):
    fid=next(k for k in sorted(K) if k.startswith(f) and K[k]["nrgb"]); d=fastread.read(K[fid]["nrgb"],e-6,n-6,e+206,n+206,conns=4); T=softscan(d,e,n,e+200,n+200,fid); im=d["img"][d["valid"]]
    if not len(im): continue
    print(fid[4:19],e,n,"darkest 0.1/1/5 % of NIR,R,G,B:",np.percentile(im,[.1,1,5],axis=0).astype(int).tolist(),"median",np.median(im,0).astype(int).tolist()); A.append(T)
T=pd.concat(A); print(len(T),{x:int((T.NIR>=x).sum()) for x in (.4,.5,.6,.7)}); q=T[T.NIR>=.5]; print(q[["area","nir_r","NIR","R","G","B","z","share","ground"]].describe(percentiles=[.1,.5,.9]).round(2).to_string())
