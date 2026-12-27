import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/sonde",S+"/search"]; sys.dont_write_bytecode=True
from see import *
from concurrent.futures import ThreadPoolExecutor
from pyproj import Transformer; from shapely.geometry import shape,Point
T=Transformer.from_crs(2056,4326,always_xy=True)
def years(E,N,out,size=11,px=300):
    p=Point(*T.transform(E,N)); F=[k for k in K if K[k]["rgb"] and K[k]["geometry"] and shape(K[k]["geometry"]).buffer(.0005).contains(p)]; print(len(F),"flights over the place",flush=True)
    def one(k):
        try: d=fastread.read(K[k]["rgb"],E-size/2-1,N-size/2-1,E+size/2+1,N+size/2+1,conns=2)
        except Exception as x: return None
        return None if d["valid"].mean()<.6 else (k,tile(d,E,N,size,px,k[4:20]+f" {d['res']*100:.0f}cm",cross=True))
    with ThreadPoolExecutor(6) as q: P=[z for z in q.map(one,sorted(F)) if z]
    print(len(P),"photos:",[k[4:14] for k,_ in P]); P=[t for _,t in P]
    if P:
        while len(P)%5: P.append(np.full_like(P[0],255))
        cv2.imwrite(out,np.vstack([np.hstack(P[i:i+5]) for i in range(0,len(P),5)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
if __name__=="__main__": years(float(sys.argv[1]),float(sys.argv[2]),sys.argv[3],*(float(x) for x in sys.argv[4:5]))
