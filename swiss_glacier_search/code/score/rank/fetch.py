"""fetch.py LIST.csv PART NPARTS SECONDS: saves the 18 x 18 m photo window around the main spot of every thing of the list (columns Eb,Nb,flight) -> win/FLIGHT/E_N.npz. Can be started again: finished ones are skipped."""
from bread import *
import json,time,pandas as pd; from concurrent.futures import ThreadPoolExecutor
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}; W=S+"/search/score/rank/win/"; HALF=9.
def name(fl,E,N): return f"{W}{fl}/{int(round(E*100))}_{int(round(N*100))}.npz"
def get(fl,E,N):
    z=np.load(name(fl,E,N)); return dict(img=z["img"],valid=z["valid"],res=float(z["res"]),E0=float(z["E0"]),N1=float(z["N1"]))
if __name__=="__main__":
    lst,part,np_,lim=sys.argv[1],int(sys.argv[2]),int(sys.argv[3]),float(sys.argv[4]); t0=time.time(); L=pd.read_csv(lst); fl=L.flight.value_counts(); w=[0]*np_; mine=[]
    for f,n in fl.items(): i=int(np.argmin(w)); w[i]+=n; mine+= [f] if i==part else []
    L=L[L.flight.isin(mine)].copy(); L=L[[not os.path.exists(name(f,e,n)) for f,e,n in zip(L.flight,L.Eb,L.Nb)]]; L["by"]=np.floor(L.Nb/51.2).astype(int); L["bx"]=np.floor(L.Eb/51.2).astype(int); L=L.sort_values(["flight","by","bx","Nb"]); print(part,"to do",len(L),flush=True)
    for f in L.flight.unique(): os.makedirs(W+f,exist_ok=True)
    J=L[["flight","Eb","Nb"]].values.tolist(); st=dict(n=0,err=0); lk=threading.Lock()
    def job(a):
        f,e,n=a
        if time.time()-t0>lim: return
        try: d=read(K[f]["nrgb"],e-HALF,n-HALF,e+HALF,n+HALF); np.savez_compressed(name(f,e,n)[:-4]+".tmp.npz",img=d["img"],valid=d["valid"],res=d["res"],E0=d["E0"],N1=d["N1"]); os.replace(name(f,e,n)[:-4]+".tmp.npz",name(f,e,n))
        except Exception as x:
            with lk: st["err"]+=1; print("ERR",f,e,n,repr(x)[:120],flush=True)
            return
        with lk:
            st["n"]+=1
            if st["n"]%200==0: print(part,st,"blocks",stat["get"],"hits",stat["hit"],round(stat["bytes"]/1e9,2),"GB",round(time.time()-t0),"s",flush=True)
    with ThreadPoolExecutor(int(sys.argv[5]) if len(sys.argv)>5 else 4) as p: list(p.map(job,J))
    print(part,"end",st,"of",len(J),"blocks",stat["get"],round(stat["bytes"]/1e9,2),"GB",round(time.time()-t0),"s",flush=True)
