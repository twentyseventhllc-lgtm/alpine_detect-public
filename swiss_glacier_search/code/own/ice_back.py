"""ice_back.py NAME E N FLIGHT [per_year_E per_year_N]: follow the piece of ice under a thing back (and forward) through all years; draw the expected place in every year and list what stands out there (red or blue)
   FLIGHT = flight on which the thing was seen; NAME = name of the output files own/back_NAME.jpg, .pkl"""
import os; os.environ.update(OMP_NUM_THREADS="1")
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,fastread,pickle,time; from motion import track; from nirsweep3 import K; from concurrent.futures import ThreadPoolExecutor
from shapely.geometry import shape,Point; from shapely.ops import transform; from pyproj import Transformer
nm,E,N,F0=sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4]; vE,vN=(float(sys.argv[5]),float(sys.argv[6])) if len(sys.argv)>6 else (0.,0.); H=120.; res=.25; cv2.setNumThreads(1)
T=Transformer.from_crs(4326,2056,always_xy=True); day=lambda k: pd.Timestamp(k[4:14]); full=next(k for k in K if k.startswith(F0))
def cover(k):
    g=K[k]["geometry"]; return bool(g) and transform(T.transform,shape(g)).buffer(0).contains(Point(E,N))
C=[k for k in K if k.startswith("kry-20") and int(k[4:8])>=2017 and cover(k)]; Y=[full]
def valid(k):
    kind="rgb" if K[k].get("rgb") else "nrgb"
    try: d=fastread.read(K[k][kind],E-4,N-4,E+4,N+4,conns=2); return d["valid"].mean()>.9 and d["res"]<.15
    except Exception: return False
for y in sorted({k[4:8] for k in C}-{full[4:8]},reverse=True):
    for k in sorted((k for k in C if k[4:8]==y),reverse=True):
        if valid(k): Y.append(k); break
print("photos used:",[k[4:18] for k in Y],flush=True)
def load(k):
    yr=(day(full)-day(k)).days/365.25; e,n=E-vE*yr/2,N-vN*yr/2; s=H+30+max(abs(vE*yr),abs(vN*yr))/2; kind="rgb" if K[k].get("rgb") else "nrgb"; d=fastread.read(K[k][kind],e-s-50,n-s-50,e+s+50,n+s+50,conns=4)
    if kind=="nrgb": x=d["img"]; x=x[...,1:4] if x.dtype==np.uint16 else x[...,:3]; d=dict(d,img=x)
    return k,d
with ThreadPoolExecutor(3) as x: D=dict(x.map(load,Y))
B=[min(d["E0"] for d in D.values()),min(d["N1"]-d["img"].shape[0]*d["res"] for d in D.values()),max(d["E0"]+d["img"].shape[1]*d["res"] for d in D.values()),max(d["N1"] for d in D.values())]
def gr(d):
    g=d["img"][...,:3].astype(np.float32).mean(2); g=g/np.median(g[d["valid"]])*110; r0=d["res"]; k=r0/res; w,h=int(round((B[2]-B[0])/res)),int(round((B[3]-B[1])/res)); M=np.float32([[k,0,(d["E0"]-B[0])/res+.5*k-.5],[0,k,(B[3]-d["N1"])/res+.5*k-.5]]); g=cv2.GaussianBlur(g,(0,0),.45*res/r0) if r0<res*.8 else g; return cv2.warpAffine(g,M,(w,h)),cv2.warpAffine(d["valid"].astype(np.uint8),M,(w,h),flags=cv2.INTER_NEAREST)>0
G={k:gr(d) for k,d in D.items()}; R=[(full,E,N,1.)]
O=sorted(Y,key=day); i0=O.index(full)
for chain in (O[:i0+1][::-1],O[i0:]):
    pos=np.array([E,N])
    for a,b in zip(chain[:-1],chain[1:]):
        yr=(day(a)-day(b)).days/365.25; P=[(pos[0]+i,pos[1]+j) for i in range(-48,49,12) for j in range(-48,49,12)]; best=None; ay=abs(yr)
        for patch in (24,36,50):
            t=track(G[a][0],G[b][0],B[0],B[3],P,res=res,patch=patch,reach=(20 if vE or vN else 45)*ay+4,guess=(-vE*yr,-vN*yr),s=3.,va=G[a][1],vb=G[b][1])
            if not len(t): continue
            g=t[(t.match>.25)&(t.gap>.05)]
            if len(g)>=4:
                m=g[["dE","dN"]].median(); k=g[np.hypot(g.dE-m.dE,g.dN-m.dN)<3.5]; sc=len(k)/len(t)
                if best is None or sc>best[0]: best=(round(sc,2),patch,len(k),len(t),k[["dE","dN"]].median().round(2).to_list(),k[["dE","dN"]].std().round(2).to_list(),round(float(k.match.median()),2))
        print(a[4:14],"->",b[4:14],"%.2f years"%yr,"(share of clear patches, patch m, n, all, shift E N, scatter, match)",best,flush=True)
        if best is None or best[0]<.2: print("   lost"); break
        pos=pos+np.array(best[4]); R.append((b,*pos,best[0])); print("     expected place %.1f / %.1f"%tuple(pos),"moved %.1f m a year"%(np.hypot(*best[4])/max(ay,.05)))
pickle.dump(dict(R=R,D={k:(D[k]["img"],D[k]["valid"],D[k]["res"],D[k]["E0"],D[k]["N1"]) for k,*_ in R}),open(S+f"/search/own/back_{nm}.pkl","wb")); rows=[]
for k,e,n,_ in sorted(R,key=lambda r:day(r[0]),reverse=True):
    d=D[k]; r,E0,N1=d["res"],d["E0"],d["N1"]; x=d["img"][...,:3].astype(np.float32); cx,cy=(e-E0)/r,(N1-n)/r; h=int(40/r); X,Yy=int(cx),int(cy); w=x[max(0,Yy-h):Yy+h,max(0,X-h):X+h]; g=np.maximum(np.median(w.reshape(-1,3),0),1); y=cv2.GaussianBlur(w,(0,0),.8)/g; hh,ww=y.shape[:2]; ox,oy=X-max(0,X-h),Yy-max(0,Yy-h); yy,xx=np.mgrid[0:hh,0:ww]; q=np.hypot((xx-ox)*r,(yy-oy)*r); L=[]
    for name,o in (("red",y[...,0]/np.maximum((y[...,1]+y[...,2])/2,.02)),("blue",y[...,2]/np.maximum((y[...,0]+y[...,1])/2,.02))):
        md=np.median(o[q<20]); sd=1.4826*np.median(np.abs(o[q<20]-md)); m=o>max(1.10,md+5*sd); c,l,st,ce=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
        for i in range(1,c):
            dd=np.hypot(ce[i][0]-ox,ce[i][1]-oy)*r
            if st[i,4]>=3 and dd<10: z=l==i; L.append((round(float(dd),1),name,round(float((ce[i][0]-ox)*r),1),round(float(-(ce[i][1]-oy)*r),1),round(float(st[i,4]*r*r),2),round(float(o[z].max()),2),*[round(float(np.median(y[...,b][z])),2) for b in range(3)]))
    print(k[4:18],"coloured places within 10 m of the expected spot (dist, colour, dE, dN, m2, strength, R,G,B against the ground):",sorted(L)[:8])
    def tile(size,px=420):
        kk=px/size; M=np.float32([[r*kk,0,(E0-(e-size/2))*kk],[0,r*kk,((n+size/2)-N1)*kk]]); a=cv2.warpAffine(d["img"][...,:3].astype(np.float32),M,(px,px),flags=cv2.INTER_CUBIC); return (np.clip((a/g-.3)/1.4,0,1)**.8*255).astype(np.uint8)
    a,b=tile(16),tile(6)
    for t,s in ((a,16),(b,6)): p=420/s; cv2.circle(t,(210,210),int(1.0*p),(255,0,255),1); cv2.line(t,(10,410),(10+int((5 if s==16 else 1)*p),410),(255,255,0),3); cv2.putText(t,f"{k[4:18]} {s} m",(5,16),0,.48,(255,255,0),1,cv2.LINE_AA)
    rows.append(np.hstack([a,b]))
while len(rows)%2: rows.append(np.zeros_like(rows[0]))
cv2.imwrite(S+f"/search/own/back_{nm}.jpg",np.vstack([np.hstack(rows[i:i+2]) for i in range(0,len(rows),2)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
