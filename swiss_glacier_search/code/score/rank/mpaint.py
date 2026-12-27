"""mpaint.py: photo measurements of all painted things that were found -> pmeas.pkl"""
from meas import *
import time; from load_painted import get
t0=time.time(); A=pd.read_pickle(O+"ptable.pkl"); SP=pd.read_pickle(O+"pspots.pkl"); G=dict(list(SP.groupby(["id","v"]))); R=[]
for r in A.itertuples():
    d=get(r.id,r.v); g=G[(r.id,r.v)]; z=measure(d,g[["E","N","area","length","width"]].values.tolist(),r.E,r.N); z["id"]=r.id; z["v"]=r.v; R.append(z)
R=pd.DataFrame(R); R.to_pickle(O+"pmeas.pkl"); print(len(R),round(time.time()-t0,1),"s; without values",R.isna().any(axis=1).sum()); print(R.describe(percentiles=[.05,.5,.95]).T[["count","5%","50%","95%"]].round(3).to_string())
