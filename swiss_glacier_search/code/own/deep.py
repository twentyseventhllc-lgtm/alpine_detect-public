"""deep.py E N HALF OUT.jpg FLIGHT [GAIN]: original pixels (GDAL) brightened for deep shade: natural x GAIN, each band alone, infrared/red"""
import sys,json,numpy as np,cv2,rasterio; from rasterio.windows import from_bounds
E,N,h=map(float,sys.argv[1:4]); out,fl=sys.argv[4:6]; g=float(sys.argv[6]) if len(sys.argv)>6 else 0
K={k["id"]:k for k in json.load(open("/data/glacier_work/search/kry_all.json"))}; k=K[fl]; R=[]
for kind in ("rgb","nrgb"):
    if not k.get(kind): continue
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="4"), rasterio.open("/vsicurl/"+k[kind]) as d: a=d.read(window=from_bounds(E-h,N-h,E+h,N+h,d.transform),boundless=True,fill_value=0).astype(np.float32)
    print(kind,a.shape,"median per band",[round(float(np.median(b)),1) for b in a],"middle 5x5",[round(float(b[b.shape[0]//2-2:b.shape[0]//2+3,b.shape[1]//2-2:b.shape[1]//2+3].mean()),1) for b in a]); Z=460
    c=a.shape[1]//2; q=max(6,int(.9/(2*h/a.shape[1]))); m=a[:,c-q:c+q,c-q:c+q]; lo=np.percentile(m,2,axis=(1,2)); hi=np.percentile(m,99,axis=(1,2)); s=np.clip((a-lo[:,None,None])/np.maximum(hi-lo,1)[:,None,None],0,1.2)
    nm=["R","G","B","N"] if (kind=="rgb" or a.dtype==np.uint8 or fl[4:8]=="2026") else ["N","R","G","B"]; T=[]; idx=[nm.index(x) for x in "RGB"] if all(x in nm for x in "RGB") else [0,1,2]
    t=lambda y: cv2.resize(np.clip(y,0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_CUBIC); T.append(t(np.dstack([s[i]*230 for i in idx])))
    for i,b in enumerate(a[:4]): T.append(t(np.dstack([s[i]*230]*3)))
    for x,l in zip(T,[kind+" stretched"]+nm[:a.shape[0]]): cv2.putText(x,l,(6,18),0,.5,(255,0,255),1,cv2.LINE_AA)
    while len(T)<5: T.append(np.full((Z,Z,3),255,np.uint8))
    R.append(np.hstack(T))
cv2.imwrite(out,np.vstack(R)[...,::-1],[1,90])
