import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]
import numpy as np, pandas as pd, pickle, time
from concurrent.futures import ProcessPoolExecutor
from kscan import items, scan_box, gallery
E0,N0,E1,N1=2624700,1089500,2625400,1090200
def one(f):
    import cv2; cv2.setNumThreads(1); R=[]
    for k in ("rgb","nrgb"):
        if not f[k]: continue
        t,km2=scan_box(f,E0,N0,E1,N1,("red","orange","yellow","blue","violet","green"),kind=k)
        if len(t): t["kind"]=k; R.append(t)
        print(f["id"],k,f"{km2:.3f} km2 with a picture, {len(t)} spots",flush=True)
        if k=="rgb" and km2>0: break
    return f,(pd.concat(R,ignore_index=True) if R else pd.DataFrame())
if __name__=="__main__":
    F=[f for f in items(E0,N0,E1,N1)]; t0=time.time()
    with ProcessPoolExecutor(3) as p: A=list(p.map(one,F))
    pickle.dump(A,open(S+"/search/out/brz_years.pkl","wb")); print("seconds",round(time.time()-t0))
    for f,t in A:
        if not len(t): continue
        h=t.h; u=t[(t.colour=="red")&h.between(-45,25)&(t.chroma>9)&(t.contrast>11)&(t.L>18)].sort_values("contrast",ascending=False).head(25)
        print("=====",f["id"],len(t),"spots; crimson:",len(u)); print(u[["E","N","length_m","width_m","azimuth","h","chroma","L","contrast","rate_km2","kind"]].round(1).to_string(index=False))
