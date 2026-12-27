# all things of both finders within R m of a place on all infrared flights of the day; prints and draws the best
import sys,os; os.environ["OMP_NUM_THREADS"]="1"; S="/data/glacier_work"; sys.path[:0]=[S+"/search/soft",S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,fastread; from nirsweep3 import K,judge; from colscan import colscan,to_rgb; from softscan import softscan; from concurrent.futures import ProcessPoolExecutor
out,day,E,N,R=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),float(sys.argv[5])
F=[k for k in sorted(K) if k.startswith("kry-"+day) and K[k].get("nrgb")]
def cell(a):
    k,e,n,s=a
    try: d=fastread.read(K[k]["nrgb"],e-6,n-6,e+s+6,n+s+6,conns=3)
    except Exception as x: return k,e,n,0.,None,None
    v=d["valid"].mean()
    if v<.05: return k,e,n,v,None,None
    T=softscan(d,e,n,e+s,n+s,k); C=colscan(d,"NRGB",e,n,e+s,n+s,k); C=C.assign(file="nrgb") if len(C) else C; g,w=judge(C,e,n,e+s,n+s); return k,e,n,v,T,g
if __name__=="__main__":
    from shapely.geometry import shape,Point; from pyproj import Transformer; p=Point(*Transformer.from_crs(2056,4326,always_xy=True).transform(E,N)); F=[k for k in F if shape(K[k]["geometry"]).buffer(.004).contains(p)]; print(F)
    s=200; n=int(np.ceil(2*R/s)); J=[(k,E-R+i*s,N-R+j*s,s) for k in F for i in range(n) for j in range(n)]
    with ProcessPoolExecutor(2) as x: Q=list(x.map(cell,J))
    for k in F: print(k,"covered %.2f"%np.mean([q[3] for q in Q if q[0]==k]))
    T=pd.concat([q[4] for q in Q if q[4] is not None and len(q[4])],ignore_index=True); C=[q[5] for q in Q if q[5] is not None and len(q[5])]; C=pd.concat(C,ignore_index=True) if C else pd.DataFrame()
    T["d"]=np.hypot(T.E-E,T.N-N); T=T[(T[["R","G"]].max(axis=1)>=.1)&(T.NIR>=.45)]; T["gr"]=T.G/T.R; T["br"]=T.B/T.R; T.to_pickle(out+"_ir.pkl")
    q=T[(T.d<R)&(T.nir_r>1.5)&(T.z>4)&~((T.NIR/T.R>2)&(T.gr>1.05))].sort_values("z",ascending=False); print(len(T),"infrared spots,",len(q),"after the plain rules"); print(q.head(40)[["E","N","d","area","length","width","nir_r","top","NIR","R","G","B","ground","pas","z","flight"]].round(2).to_string(index=False))
    if len(C): C["d"]=np.hypot(C.E-E,C.N-N); C.to_pickle(out+"_col.pkl"); print("colour things:"); print(C[C.d<R].drop(columns=[c for c in ("file",) if c in C]).round(2).to_string(index=False)[:3500])
