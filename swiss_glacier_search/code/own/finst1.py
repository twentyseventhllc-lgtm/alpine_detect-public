import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,fastread; from nirsweep3 import K; from shapely.geometry import shape,Point; from pyproj import Transformer
T=Transformer.from_crs(2056,4326,always_xy=True)
def flights(E,N):
    p=Point(*T.transform(E,N)); return sorted(k for k in K if K[k]["geometry"] and shape(K[k]["geometry"]).buffer(.0005).contains(p))
def crop(k,kind,E,N,s):
    try: d=fastread.read(K[k][kind],E-s/2,N-s/2,E+s/2,N+s/2,conns=3)
    except Exception as x: return None
    return d
if __name__=="__main__":
    for E,N in ((2654826.5,1155272.1),(2667653.1,1143434.9)):
        print(E,N)
        for k in flights(E,N):
            r=[]
            for kind in ("rgb","nrgb"):
                if not K[k].get(kind): continue
                d=crop(k,kind,E,N,8); 
                if d is None: r.append(kind+" fail"); continue
                r.append("%s res %.2f valid %.2f %s mean %s"%(kind,d["res"],d["valid"].mean(),d["img"].dtype,np.round(d["img"].reshape(-1,d["img"].shape[2]).mean(0),0)))
            print("  ",k,"|".join(r))
