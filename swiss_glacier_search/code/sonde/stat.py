import sys,math,glob; sys.dont_write_bytecode=True; sys.path.insert(0,"."); import numpy as np,pandas as pd; from near import table
S="/data/glacier_work/search/"
v=pd.read_pickle(S+"review/r3_ua_b/cache/strong_once.pkl"); v=v[v.day>="2021-10-01"].reset_index(drop=True); print(len(v),"strong red things seen on one day only, Oct 2021 on:",v.groupby(["area","day"]).size().to_dict())
R=pd.DataFrame([r for r in table(sorted(glob.glob("site_*.json"))) if r["fell"] and r["alt"]<6000 and r["vh"] is not None and r["vv"] is not None]); R["day"]=R["last"].str[:10]; g=2600.; t=np.where(R.vv<-.5,np.maximum(0,R.alt-g)/np.maximum(.5,-R.vv),0); hd=np.radians(R.hd.fillna(0).astype(float)); R["dE"]=t*R.vh*np.sin(hd); R["dN"]=t*R.vh*np.cos(hd); print(len(R),"sondes followed to below 6000 m")
def dist(E,N,day,days=430):
    """smallest distance from the thing to the line from the last position to the place reached with unchanged wind"""
    d0=pd.Timestamp(day); q=R[(R.day<day)&(R.day>=(d0-pd.Timedelta(days=days)).strftime("%Y-%m-%d"))]; f=np.clip(((E-q.E)*q.dE+(N-q.N)*q.dN)/np.maximum(q.dE**2+q.dN**2,1),0,1); d=np.hypot(E-q.E-f*q.dE,N-q.N-f*q.dN); i=d.idxmin(); return d[i],q.serial[i],q["last"][i]
A=[dist(r.E,r.N,r.day) for r in v.itertuples()]; v["d"]=[a[0] for a in A]; v["serial"]=[a[1] for a in A]; v["landed"]=[a[2][:10] for a in A]
print(v.sort_values("d")[["area","day","E","N","length_m","width_m","contrast","chroma","h","crowd","d","serial","landed"]].head(16).round(1).to_string())
rng=np.random.default_rng(0); B=[]
for k in range(60):
    a=rng.uniform(0,2*np.pi); s=rng.uniform(4000,12000); B.append([dist(r.E+s*np.cos(a),r.N+s*np.sin(a),r.day)[0] for r in v.sample(min(len(v),60),random_state=k).itertuples()])
B=np.concatenate(B); 
for lim in (200,300,500): print("within",lim,"m of a landing line:",(v.d<lim).sum(),"of",len(v),"=",round((v.d<lim).mean(),3),"; shifted places by chance",round((B<lim).mean(),4),"-> expected",round((B<lim).mean()*len(v),1))
