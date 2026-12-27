"""cs.py LIST.csv OUT_PREFIX [FROM TO] : contact sheets from the ORIGINAL files only (GDAL): each thing 4 m natural | 4 m strong | 24 m natural ; 5 per row x 6 rows.  LIST needs E,N,flight (+ optional label columns z,cls,why)"""
import sys,json,numpy as np,cv2,pandas as pd,rasterio; from rasterio.windows import from_bounds; from concurrent.futures import ThreadPoolExecutor as TP
import threading; cv2.setNumThreads(1)
K={k["id"]:k for k in json.load(open("/data/glacier_work/search/kry_all.json"))}; L=pd.read_csv(sys.argv[1]); out=sys.argv[2]; a,b=(int(sys.argv[3]),int(sys.argv[4])) if len(sys.argv)>4 else (0,len(L)); L=L.iloc[a:b]; loc=threading.local()
def full(f):
    f=str(f); f=f if f.startswith("kry-") else "kry-"+f
    return f if f in K else next((i for i in K if i.startswith(f)),None)
def src(f,kind):
    if not hasattr(loc,"d"): loc.d={}
    if (f,kind) not in loc.d: loc.d[(f,kind)]=rasterio.open("/vsicurl/"+K[f][kind])
    return loc.d[(f,kind)]
def grab(f,E,N,h):
    for kind in ("rgb","nrgb"):
        if not K[f].get(kind): continue
        d=src(f,kind); idx=[1,2,3] if kind=="rgb" or "rgbn" in K[f]["nrgb"] else [2,3,4]
        x=d.read(idx,window=from_bounds(E-h,N-h,E+h,N+h,d.transform),boundless=True,fill_value=0).astype(np.float32)
        if (x.min(0)>0).mean()>.5: return x.transpose(1,2,0)
    return None
def show(x,px,strong=False):
    if x is None: return np.full((px,px,3),60,np.uint8)
    ok=x.min(2)>0; m=x[ok]; l=np.percentile(m.mean(1),50); y=x*(110/max(l,1))
    if strong:
        med=np.median(m,axis=0)*(110/max(l,1)); g=y.mean(2,keepdims=True); c=(y/med*110)-(y/med*110).mean(2,keepdims=True); y=g+c*2.4
    return cv2.resize(np.clip(y,0,255).astype(np.uint8),(px,px),interpolation=cv2.INTER_CUBIC)
def one(t):
    i,r=t; f=full(r.flight)
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="4",GDAL_HTTP_RETRY_DELAY="1"):
        try: big=grab(f,r.E,r.N,12)
        except Exception as x: big=None
    P=150
    if big is None: s=np.full((P,3*P,3),60,np.uint8)
    else:
        n=big.shape[0]; q=int(round(n*2/12)/1); c=n//2; sm=big[c-q:c+q,c-q:c+q]
        md=np.median(big.reshape(-1,3),axis=0); l=np.percentile(big.mean(2),50)
        def st(x,strong):
            y=x*(110/max(l,1))
            if strong: z=x/np.maximum(md,1)*110; y=x.mean(2,keepdims=True)*(110/max(l,1))+(z-z.mean(2,keepdims=True))*2.4
            return cv2.resize(np.clip(y,0,255).astype(np.uint8),(P,P),interpolation=cv2.INTER_CUBIC)
        s=np.hstack([st(sm,0),st(sm,1),st(big,0)])
    s=s[...,::-1].copy(); s[:,P-1]=0; s[:,2*P-1]=0; bar=np.full((15,3*P,3),235,np.uint8); lab=f"#{i} {str(r.flight).replace('kry-','')[2:10]} "+(f"z{r.z:.0f} {r.cls} " if hasattr(r,"z") else "")+f"{r.E:.0f}/{r.N:.0f}"
    cv2.putText(bar,lab,(3,11),cv2.FONT_HERSHEY_SIMPLEX,.36,(0,0,0),1,cv2.LINE_AA); s=np.vstack([bar,s]); return cv2.copyMakeBorder(s,1,2,1,3,cv2.BORDER_CONSTANT,value=(0,0,0))
with TP(10) as p: T=list(p.map(one,[(i,r) for i,r in zip(L.index,L.itertuples())]))
C,R=4,8
for k in range(0,len(T),C*R):
    t=T[k:k+C*R]; t+= [np.zeros_like(T[0])]*((-len(t))%C); im=np.vstack([np.hstack(t[j:j+C]) for j in range(0,len(t),C)]); fn=f"{out}_{k//(C*R):02d}.jpg"; cv2.imwrite(fn,im,[1,90]); print(fn,im.shape)
