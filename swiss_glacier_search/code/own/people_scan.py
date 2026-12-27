"""people_scan.py FULLID E0 N0 E1 N1 OUT_PREFIX [TOP=48] : every strongly coloured thing (any colour, also infrared-bright) in a big window of ONE original infrared photo, whether near ice or not; list + sheet (5 m natural, strong, infrared as red | 14 m natural)"""
import sys,json,os,numpy as np,cv2; os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",GDAL_HTTP_MULTIRANGE="YES",GDAL_HTTP_MAX_RETRY="4"); import rasterio; from rasterio.windows import from_bounds; from concurrent.futures import ThreadPoolExecutor
f=sys.argv[1]; E0,N0,E1,N1=map(float,sys.argv[2:6]); out=sys.argv[6]; top=int(sys.argv[7]) if len(sys.argv)>7 else 48
q=[k for k in json.load(open("/data/glacier_work/search/kry_all.json")) if f in k["id"] and k.get("nrgb")][0]; T=100; M=6
def rd(e,n,w):
    with rasterio.open("/vsicurl/"+q["nrgb"]) as d: x=d.read(window=from_bounds(e,n,e+w,n+w,d.transform),boundless=True,fill_value=0).astype(np.float32); ty=d.dtypes[0]; r=d.res[0]
    return (x[[3,0,1,2]] if ty=="uint8" else x),r
def tile(p):
    e,n=p; x,r=rd(e-M,n-M,T+2*M); v=x.max(0)>0
    if v.mean()<.05: return []
    x=np.stack([cv2.GaussianBlur(c,(0,0),.8) for c in x])+20; L=np.log(x); C=np.stack([L[1]-L[2],L[3]-L[2],L[0]-(L[1]+L[2])/2])   # R/G, B/G, infrared/(R,G)
    s=[cv2.resize(c,None,fx=.2,fy=.2,interpolation=cv2.INTER_AREA) for c in C]; bg=[]
    for c in s:
        lo,hi=np.percentile(c,[.5,99.5]); g=np.clip((c-lo)/(hi-lo+1e-6)*255,0,255).astype(np.uint8); bg.append(cv2.resize(cv2.medianBlur(g,31).astype(np.float32),(x.shape[2],x.shape[1]))/255*(hi-lo)+lo)
    D=C-np.stack(bg); m=L.mean(0); lum=m-cv2.GaussianBlur(m,(0,0),15); D[2]*=.6
    red=D[0]-np.maximum(D[1],0)*.3; blue=D[1]; ir=D[2]; S=np.maximum.reduce([red*1.0,blue*.9,-D[0]*1.1,(np.abs(D[0])+np.abs(D[1]))*.6+ir*.4]); S=np.where((lum>-.9)&v,S,0); B=(S>.33).astype(np.uint8); k,lab,st,ce=cv2.connectedComponentsWithStats(B,connectivity=8); R=[]
    for i in range(1,k):
        A=st[i,4]*r*r
        if A<.06 or A>6: continue
        x0,y0,w,h=st[i,:4]; b=lab[y0:y0+h,x0:x0+w]==i; cx,cy=ce[i]; ee,nn=e-M+(cx+.5)*r,n+T+M-(cy+.5)*r
        if not(e<=ee<e+T and n<=nn<n+T): continue
        R.append((ee,nn,A,float(S[y0:y0+h,x0:x0+w][b].mean()),*[float(D[c][y0:y0+h,x0:x0+w][b].mean()) for c in range(3)],float(lum[y0:y0+h,x0:x0+w][b].mean())))
    return R
P=[(e,n) for e in np.arange(E0,E1,T) for n in np.arange(N0,N1,T)]
with ThreadPoolExecutor(4) as ex: R=[r for t in ex.map(tile,P) for r in t]
import pandas as pd; d=pd.DataFrame(R,columns=["E","N","area","S","rg","bg","ir","lum"]); d["score"]=d.S*np.sqrt(np.minimum(d.area,1.0)); d=d.sort_values("score",ascending=False).reset_index(drop=True); d.to_csv(out+".csv",index=False); print(q["id"],"tiles",len(P),"things",len(d)); print(d.head(30).round(2).to_string())
def pic(i):
    t=d.iloc[i]; h=9; x,r=rd(t.E-h,t.N-h,2*h); ok=x.max(0)>0; ir=x[0]; rgb=np.dstack(x[1:4]); g=np.median(rgb[ok],0); rgb=rgb*(118/g); y=np.log((rgb+3)/121); l=y.mean(2,keepdims=True); st=np.exp(np.clip(l*1.1,-1.6,1.1)+np.clip((y-l)*2.4,-1.2,1.2))*108; Z=230; o=[]
    for v,z in ((rgb,5),(st,5),(np.dstack([ir*118/np.median(ir[ok]),rgb[...,0],rgb[...,1]]),5),(rgb,14)):
        s=Z/z; A=np.float32([[r*s,0,-(h-z/2)*s+.5*r*s-.5],[0,r*s,-(h-z/2)*s+.5*r*s-.5]]); o.append(np.clip(cv2.warpAffine(np.float32(v),A,(Z,Z),flags=cv2.INTER_CUBIC),0,255).astype(np.uint8))
    p=np.hstack(o); b=np.full((16,p.shape[1],3),235,np.uint8); cv2.putText(b,f"{i} {t.E:.1f}/{t.N:.1f} {t.area:.2f} m2",(3,12),0,.42,(0,0,0),1,cv2.LINE_AA); return np.vstack([b,p])
n=min(top,len(d)); 
with ThreadPoolExecutor(6) as ex: Q=list(ex.map(pic,range(n)))
while len(Q)%3: Q.append(np.zeros_like(Q[0]))
for s in range(0,len(Q),24): cv2.imwrite(f"{out}_{s//24}.jpg",np.vstack([np.hstack(Q[j:j+3]) for j in range(s,min(s+24,len(Q)),3)])[...,::-1],[1,88])
