"""t01_bands.py: band order of the infrared files (2024, 2026, some older): file type, and which band agrees with R, G, B of the rgb file of the same flight (or of another flight of the same place)"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,json; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np,cv2; cv2.setNumThreads(1); import fastread
from shapely.geometry import shape,Point; from shapely.ops import transform; from pyproj import Transformer
from icenow import on
T=Transformer.from_crs(4326,2056,always_xy=True); K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
def info(u):
    t,p,m,res,X,Y,nd=fastread.page(u); return f"{p.shape} {p.dtype} photometric {p.photometric!s} extrasamples {p.extrasamples} planar {int(p.planarconfig)} compression {p.compression!s} tile {p.tilelength}x{p.tilewidth} res {res} nodata {nd} mask {'yes' if m is not None else 'no'}"
def spots(k,n=60,seed=1,other=None):
    g=transform(T.transform,shape(k["geometry"])).buffer(0)
    if other is not None: g=g.intersection(transform(T.transform,shape(other["geometry"])).buffer(0))
    if g.is_empty: return []
    r=np.random.default_rng(seed); x0,y0,x1,y1=g.bounds; e=r.uniform(x0,x1,20000); m=r.uniform(y0,y1,20000); k=on(e,m); o=[]
    for a,b in zip(e[k],m[k]):
        if g.contains(Point(a,b)): o.append((a,b))
        if len(o)>=n: break
    return o
def comp(a,b,name,size=60.,n=4,seed=1):
    """correlation of each band of file a with each band of file b at the same places"""
    C=[]; M=[]
    for e,nn in spots(K[a[0]],12,seed,K[b[0]]):
        try: p=fastread.read(K[a[0]][a[1]],e-size/2,nn-size/2,e+size/2,nn+size/2,conns=4); q=fastread.read(K[b[0]][b[1]],e-size/2,nn-size/2,e+size/2,nn+size/2,conns=4)
        except Exception as x: print("  err",str(x)[:100]); continue
        if p["valid"].mean()<.9 or q["valid"].mean()<.9: continue
        f=lambda d: cv2.resize(d["img"].astype(np.float32),(200,200),interpolation=cv2.INTER_AREA).reshape(200*200,-1)
        P,Q=f(p),f(q); C.append([[np.corrcoef(P[:,i],Q[:,j])[0,1] for j in range(Q.shape[1])] for i in range(P.shape[1])]); M.append((np.median(P,0),np.median(Q,0)))
        if len(C)>=n: break
    if not C: print(name,": no common place"); return
    print(name,"| rows = bands 1.. of",a,"| columns = bands of",b); print(np.round(np.mean(C,0),3)); print("  medians of the bands:",np.round(np.mean([m[0] for m in M],0),1),"|",np.round(np.mean([m[1] for m in M],0),1),flush=True)
if __name__=="__main__":
    if sys.argv[1]=="pair":
        for q in sys.argv[2:]:
            a,ka,b,kb=q.split(","); print(a,ka,info(K[a][ka]),flush=True); comp((a,ka),(b,kb),q)
        sys.exit()
    for i in sys.argv[1:]:
        for kind in ("nrgb","rgb"):
            if K[i][kind]: print(i,kind,info(K[i][kind]),flush=True)
        if K[i]["nrgb"] and K[i]["rgb"]: comp((i,"nrgb"),(i,"rgb"),i)
