"""mreal.py PART NPARTS: photo measurements of the real things whose windows are saved -> rmeas_PART.pkl (keeps earlier results; key = flight, main spot)"""
from meas import *
import time; from fetch import get,name
part,np_=int(sys.argv[1]),int(sys.argv[2]); lim=float(sys.argv[3]) if len(sys.argv)>3 else 50; t0=time.time(); T=pd.read_pickle(O+"things.pkl"); Z=pd.read_pickle(O+"spots.pkl"); T["key"]=[f"{f}/{int(round(e*100))}_{int(round(n*100))}" for f,e,n in zip(T.flight,T.Eb,T.Nb)]; T["sig"]=[f"{k}|{n}|{a:.2f}" for k,n,a in zip(T.key,T.n,T.area)]; f=O+f"rmeas_{part}.pkl"; old=pd.read_pickle(f) if os.path.exists(f) else pd.DataFrame(dict(sig=[])); done=set(old.sig)
have=set()
for q in os.listdir(O+"win"): have|={q+"/"+x[:-4] for x in os.listdir(O+"win/"+q) if x.endswith(".npz") and not x.endswith(".tmp.npz")}
T=T[T.key.isin(have)&~T.sig.isin(done)]; T=T[[hash_%np_==part for hash_ in (T.Eb*100).round().astype(int)]]; G=Z[Z.g.isin(T.index)].groupby("g"); G={k:g[["E","N","area","length","width"]].values.tolist() for k,g in G}; R=[]
for r in T.itertuples():
    if time.time()-t0>lim: break
    try: z=measure(get(r.flight,r.Eb,r.Nb),G[r.Index],r.E,r.N); z["sig"]=r.sig; R.append(z)
    except Exception as x: print(r.key,repr(x)[:100])
pd.concat([old,pd.DataFrame(R)],ignore_index=True).to_pickle(f); print(part,"new",len(R),"of",len(T),"before",len(old),round(time.time()-t0,1),"s")
