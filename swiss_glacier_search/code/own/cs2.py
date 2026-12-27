"""cs2.py LIST.csv OUT_PREFIX FROM TO [boost=1.7] : compact contact sheets, ORIGINAL files only: each thing 4 m (colour a little stronger) | 14 m natural ; 9 x 12 per page; label = index in the list. LIST needs E,N,flight"""
import sys,json,numpy as np,cv2,pandas as pd,rasterio,threading; from rasterio.windows import from_bounds; from concurrent.futures import ThreadPoolExecutor as TP
cv2.setNumThreads(1); K={k["id"]:k for k in json.load(open("/data/glacier_work/search/kry_all.json"))}; O=dict(a.split("=") for a in sys.argv[5:]); BO=float(O.get("boost",1.7)); L=pd.read_csv(sys.argv[1]).iloc[int(sys.argv[3]):int(sys.argv[4])]; loc=threading.local(); P=96; H=7.2
def full(f):
    f=str(f); f=f if f.startswith("kry-") else "kry-"+f
    return f if f in K else next((i for i in K if i.startswith(f)),None)
def src(f,kind):
    if not hasattr(loc,"d"): loc.d={}
    if (f,kind) not in loc.d:
        if len(loc.d)>12: loc.d.popitem()[1].close()
        loc.d[(f,kind)]=rasterio.open("/vsicurl/"+K[f][kind])
    return loc.d[(f,kind)]
def one(t):
    i,r=t; f=full(r.flight); big=None
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="4",GDAL_HTTP_RETRY_DELAY="1"):
        for kind in ("rgb","nrgb"):
            if not K[f].get(kind): continue
            try:
                d=src(f,kind); idx=[1,2,3] if kind=="rgb" or f[4:8]=="2026" else [2,3,4]; x=d.read(idx,window=from_bounds(r.E-H,r.N-H,r.E+H,r.N+H,d.transform),boundless=True,fill_value=0).astype(np.float32)
                if (x.min(0)>0).mean()>.5: big=x.transpose(1,2,0); break
            except Exception as e: pass
    if big is None: s=np.full((P,2*P,3),60,np.uint8)
    else:
        n=big.shape[0]; c=n//2; q=int(round(n*2/(2*H))); md=np.maximum(np.median(big.reshape(-1,3),0),1); l=md.mean(); cc=.7
        y=big/l*118; y=y*(1-cc)+big/md*118*cc; g=y.mean(2,keepdims=True); z=g+(y-g)*BO
        s=np.hstack([cv2.resize(np.clip(a,0,255).astype(np.uint8),(P,P),interpolation=cv2.INTER_CUBIC if a.shape[0]<P else cv2.INTER_AREA) for a in (z[c-q:c+q,c-q:c+q],y)])
    s=s[...,::-1].copy(); s[:,P-1:P]=0; b=np.full((11,2*P,3),235,np.uint8); cv2.putText(b,f"{i} {f[6:14]}",(2,9),0,.33,(0,0,0),1,cv2.LINE_AA); return cv2.copyMakeBorder(np.vstack([b,s]),0,2,0,4,cv2.BORDER_CONSTANT)
with TP(12) as p: T=list(p.map(one,[(i,r) for i,r in zip(L.index,L.itertuples())]))
C,R=9,12
for k in range(0,len(T),C*R):
    t=T[k:k+C*R]; t+=[np.zeros_like(T[0])]*((-len(t))%C); im=np.vstack([np.hstack(t[j:j+C]) for j in range(0,len(t),C)]); fn=f"{sys.argv[2]}_{(int(sys.argv[3])+k)//(C*R):02d}.jpg"; cv2.imwrite(fn,im,[1,90]); print(fn,im.shape)
