"""pack.py [LIMIT]: from final.pkl (sheet, idx, flight, E, N, Eb, Nb, pid, pv + table values): sheets/sheet_NNN.jpg and zdata/NNN_II.npz. Real and painted things go through the same lines; no file here says which is which or where it is."""
from draw import *; from fetch import get; from load_painted import get as pget; import time
SC=S+"/search/score/"
def window(t): return get(t.flight,t.Eb,t.Nb) if t.pid<0 else pget(int(t.pid),int(t.pv))
def info(t): return np.array([t.n,t.area,t.amax,t.lmax,t.wmax,t.NIR,t.R,t.G,t.B,t.nir_w,t.top],np.float32)
if __name__=="__main__":
    lim=float(sys.argv[1]) if len(sys.argv)>1 else 55; what=sys.argv[2] if len(sys.argv)>2 else "both"; t0=time.time(); F=pd.read_pickle(O+"final.pkl"); os.makedirs(SC+"zdata",exist_ok=True); os.makedirs(SC+"sheets",exist_ok=True); n=m=0
    for s,g in F.groupby("sheet"):
        if time.time()-t0>lim: print("time limit at sheet",s); break
        f=f"{SC}sheets/sheet_{s:03d}.jpg"; g=g.sort_values("idx"); need=not os.path.exists(f) and what in("both","sheets"); T=[]
        for t in g.itertuples():
            z=f"{SC}zdata/{s:03d}_{t.idx:02d}.npz"; w=f"{O}zw/{s:03d}_{t.idx:02d}.npz"; nz=what in("both","zoom") and not os.path.exists(z) and os.path.exists(w)
            if not (need or nz): continue
            d=window(t)
            if need: T.append(tile(d,t.E,t.N,str(t.idx)))
            if nz:
                q=np.load(w); a=crop(d,t.E,t.N,2.9); b=q["b"]; v=q["v"]; medw=np.maximum(np.median(b[v],0),1.).astype(np.float32) if v.any() else np.ones(4,np.float32); tmp=z[:-4]+".tmp.npz"; np.savez_compressed(tmp,a=a["img"],b=b,med=balance(d,t.E,t.N),medw=medw,ga=np.array([a["res"],a["E0"]-t.E,a["N1"]-t.N]),gb=np.array([float(q["r"]),float(q["dx"]),float(q["dy"])]),info=info(t)); os.replace(tmp,z); m+=1
        if need: sheet(T,f); n+=1
    print("sheets new",n,"zoom files new",m,round(time.time()-t0,1),"s; sheets there",len(os.listdir(SC+"sheets")),"zoom files there",sum(x.endswith(".npz") for x in os.listdir(SC+"zdata")))
