"""flow.py E N FLIGHT_FIND FLIGHT_OTHER[,FLIGHT_OTHER2..] [SEARCH_M=60] [PATCH_M=40]: where was / will be the ground of this place on other flights? normalised cross-correlation of the original files (grey, local contrast), several patch sizes; prints shift dE,dN (place on the other flight minus place of the find) and how sure (peak, second peak)"""
import sys,json,numpy as np,cv2,rasterio; from rasterio.windows import from_bounds
K={k["id"]:k for k in json.load(open("/data/glacier_work/search/kry_all.json"))}
def rd(k,E,N,h,res=.2):
    kind="rgb" if k.get("rgb") else "nrgb"
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="4"), rasterio.open("/vsicurl/"+k[kind]) as d:
        b=d.bounds
        if not (b.left<E<b.right and b.bottom<N<b.top): return None
        n=int(round(2*h/res)); a=d.read([1,2,3],window=from_bounds(E-h,N-h,E+h,N+h,d.transform),out_shape=(3,n,n),boundless=True,fill_value=0,resampling=rasterio.enums.Resampling.average).astype(np.float32)
    return a.mean(0),(a.max(0)>0)
def norm(g,v):
    m=cv2.GaussianBlur(g*v,(0,0),12)/np.maximum(cv2.GaussianBlur(v.astype(np.float32),(0,0),12),.05); s=np.sqrt(np.maximum(cv2.GaussianBlur(((g-m)*v)**2,(0,0),12),1)); return np.clip((cv2.GaussianBlur(g,(0,0),.8)-m)/s,-2.5,2.5)*v
def shift(E,N,fa,fb,S=60,P=40,res=.2):
    a=rd(fa,E,N,P/2,res); b=rd(fb,E,N,P/2+S,res)
    if a is None or b is None or a[1].mean()<.7 or b[1].mean()<.2: return None
    A,B=norm(*[a[0],a[1]]),norm(*[b[0],b[1]]); r=cv2.matchTemplate(B.astype(np.float32),A.astype(np.float32),cv2.TM_CCOEFF_NORMED); _,mx,_,p=cv2.minMaxLoc(r); q=r.copy(); w=int(3/res); q[max(0,p[1]-w):p[1]+w+1,max(0,p[0]-w):p[0]+w+1]=-1; return (p[0]*res-S,S-p[1]*res,float(mx),float(q.max()))
if __name__=="__main__":
    E,N=float(sys.argv[1]),float(sys.argv[2]); g=lambda s:[v for i,v in K.items() if i.startswith("kry-"+s)]; S=float(sys.argv[5]) if len(sys.argv)>5 else 60; P=float(sys.argv[6]) if len(sys.argv)>6 else 40; fa=next(k for k in g(sys.argv[3]) if rd(k,E,N,3) is not None and rd(k,E,N,3)[1].mean()>.9)
    for s in sys.argv[4].split(","):
        for k in g(s):
            for p in (P,P*.6,P*1.7):
                r=shift(E,N,fa,k,S,p)
                if r: print(k["id"][4:17],"patch %.0f m  dE %+.1f dN %+.1f  peak %.2f second %.2f"%(p,*r),flush=True)
