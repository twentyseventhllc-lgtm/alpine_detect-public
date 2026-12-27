import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,time,pandas as pd; from t04_known import patch,KN; from colscan import colscan
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
for k in KN:
    d=patch(*k)
    if d["valid"].mean()<.3: continue
    t0=time.time(); T=colscan(d,"NRGB" if k[4]=="nrgb" else "RGB",k[1]-30,k[2]-30,k[1]+30,k[2]+30,k[3]); dt=time.time()-t0
    if not len(T): print("==",k[0],"nothing"); continue
    T["dist"]=np.hypot(T.E-k[1],T.N-k[2]).round(1); q=T[T.dist<4].sort_values("s",ascending=False); print("==",k[0],"| spots in the 60 m patch",len(T),"| near it",len(q),"| %.2f s"%dt); print(q.drop(columns=["E","N","flight"]).head(8).to_string(index=False)); o=T[T.dist>=4].sort_values("s",ascending=False).head(4); print("   others:"); print(o.drop(columns=["flight"]).to_string(index=False))
