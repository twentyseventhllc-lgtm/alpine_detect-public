"""nirscan.py: things that are much brighter in near infrared than ice and stone (clothing, plastic, plants), also dull or black ones, on the flights with an infrared band (2024 partly, 2025, 2026)
    scan(f, E0, N0, E1, N1) -> table E, N, size, nir_r (near infrared over red against the surroundings, 1 = like the ground), red, dark ...
    python nirscan.py OUT.csv E0 N0 E1 N1 YEAR [workers]"""
import sys, os; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2, pandas as pd, time
from kry import items, read
def ratio(x, r=.1):
    """x: 4 band picture (NIR, R, G, B). Local contrast: near infrared as a multiple of what the visible bands lead one to expect, surroundings = 1"""
    x=cv2.GaussianBlur(x.astype(np.float32),(0,0),.8*.1/r if r<.15 else .5); vis=(x[...,1]+x[...,2])/2; q=x[...,0]/np.maximum(vis,1)
    return q,vis
def scan(f, E0, N0, E1, N1, margin=6., lo=1.45, amin=.06, amax=6.):
    d=read(f["nrgb"],E0-margin,N0-margin,E1+margin,N1+margin); r=d["res"]; v=d["valid"]
    if v.mean()<.02: return pd.DataFrame(),0.
    x=d["img"].astype(np.float32); q,vis=ratio(x,r); q[~v]=np.nan
    k=int(round(4./r)); small=cv2.resize(np.nan_to_num(q,nan=0),None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA); w=cv2.resize(v.astype(np.float32),None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA)
    s8=np.where(w>.5,small/np.maximum(w,1e-3),np.nan); fill=np.nanmedian(s8); s8=np.where(np.isfinite(s8),s8,fill).astype(np.float32); m=s8.copy()
    for _ in range(3): m=cv2.medianBlur(m,5)
    bg=cv2.resize(m,(x.shape[1],x.shape[0]),interpolation=cv2.INTER_LINEAR); c=np.nan_to_num(q/np.maximum(bg,1e-3),nan=1.)
    b=(c>lo)&v&(x[...,0]>np.nanpercentile(x[...,0][v],5)); n,lb,st,ce=cv2.connectedComponentsWithStats(b.astype(np.uint8),8); R=[]
    vm=cv2.blur(vis,(k,k)); 
    for i in range(1,n):
        a=st[i,4]*r*r
        if a<amin or a>amax: continue
        X=ce[i]; E,N=d["E0"]+(X[0]+.5)*r,d["N1"]-(X[1]+.5)*r
        if not(E0<=E<E1 and N0<=N<N1): continue
        y0,y1,x0,x1=st[i,1],st[i,1]+st[i,3],st[i,0],st[i,0]+st[i,2]; mm=lb[y0:y1,x0:x1]==i; cc=c[y0:y1,x0:x1][mm]; xx=x[y0:y1,x0:x1][mm]; yy,xs=np.nonzero(mm); pts=np.stack([xs,yy],1).astype(np.float32); (_,(ww,hh),_)=cv2.minAreaRect(pts); L,W=max(ww,hh)*r+r,min(ww,hh)*r+r
        g=max(10,k); Y0,Y1,X0,X1=max(0,y0-g),y1+g,max(0,x0-g),x1+g; ring=c[Y0:Y1,X0:X1]; share=float((ring>1.2).mean())
        bgc=np.median(x[Y0:Y1,X0:X1].reshape(-1,4),0); rel=xx.mean(0)/np.maximum(bgc,1)
        R.append(dict(E=round(E,2),N=round(N,2),area=round(a,2),length=round(L,2),width=round(W,2),nir_r=float(cc.mean()),top=float(np.percentile(cc,95)),share=share,NIR=rel[0],R=rel[1],G=rel[2],B=rel[3],bgq=float(np.median(bg[y0:y1,x0:x1])),flight=f["id"]))
    return pd.DataFrame(R),float(v[int(margin/r):-int(margin/r),int(margin/r):-int(margin/r)].mean())*(E1-E0)*(N1-N0)/1e6
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor, as_completed
    out,E0,N0,E1,N1,year=sys.argv[1],*map(float,sys.argv[2:6]),sys.argv[6]; W=int(sys.argv[7]) if len(sys.argv)>7 else 4; t0=time.time(); F=[f for f in items(E0,N0,E1,N1) if f["nrgb"] and f["day"].startswith(year)]; print(len(F),"flights",[f["id"] for f in F],flush=True); c=200.; J=[]
    from pyproj import Transformer; from shapely.geometry import shape, box; from shapely.ops import transform
    T=Transformer.from_crs(4326,2056,always_xy=True)
    for f in F:
        g=transform(T.transform,shape(f["geometry"])).buffer(200) if f.get("geometry") else None
        for e in np.arange(E0,E1,c):
            for n in np.arange(N0,N1,c):
                if g is None or g.intersects(box(e,n,e+c,n+c)): J.append((f,e,n,min(e+c,E1),min(n+c,N1)))
    print(len(J),"cells",flush=True); A=[]; km=0.; D=0
    with ProcessPoolExecutor(W) as p:
        for z in as_completed([p.submit(scan,*j) for j in J]):
            D+=1
            try: t,k=z.result(); km+=k; A.append(t)
            except Exception as e: print("ERR",str(e)[:160],flush=True)
            if D%100==0: print(time.strftime("%H:%M:%S"),D,"of",len(J),round(km,2),"km2",sum(map(len,A)),"spots",round(time.time()-t0),"s",flush=True); pd.concat(A).to_csv(out,index=False)
    t=pd.concat(A) if A else pd.DataFrame(); t.to_csv(out,index=False); print("done",len(t),"spots",round(km,2),"km2",round(time.time()-t0),"s")
