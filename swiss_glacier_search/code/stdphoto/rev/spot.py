"""spot.py "E,N,YEAR" ... : colour of the thing itself (within 0.7 m of the place) against the ground in a ring 1.5-5 m around it, countrywide photo, original pixels.
prints for the reddest / bluest / darkest / brightest patch: colour ratios relative to the ground, size, and how often a patch as strong as this occurs within 25 m"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,fastread; T=pd.read_csv(S+"/search/stdphoto/tiles.csv")
for a in sys.argv[1:]:
    E,N,y=a.split(","); E,N,y=float(E),float(N),int(y); q=T[(T.tE==int(E//1000))&(T.tN==int(N//1000))&(T.year==y)]
    if not len(q): print(a,"no tile"); continue
    h=25; e0,n0,e1,n1=max(E-h,E//1000*1000),max(N-h,N//1000*1000),min(E+h,E//1000*1000+1000),min(N+h,N//1000*1000+1000); d=fastread.read(q.href.iloc[0],e0,n0,e1,n1,conns=6); x=d["img"][...,:3].astype(np.float32); x=cv2.GaussianBlur(x,(0,0),1.2)
    c,r=(E-d["E0"])/.1,(d["N1"]-N)/.1; Y,X=np.mgrid[:x.shape[0],:x.shape[1]]; R=np.hypot(X-c,Y-r)*.1; ring=(R>1.5)&(R<5); g=np.maximum(np.median(x[ring],0),1); z=x/g; br=z.mean(2); rg=z[...,0]/np.maximum(z[...,1],.02); bg=z[...,2]/np.maximum(z[...,1],.02); near=R<.7
    print(f"{E:.1f}/{N:.1f} {y} ground RGB {g.round(0).tolist()}"); 
    for name,f in (("reddest",rg),("bluest",bg/np.maximum(rg,.02)),("darkest",-br),("brightest",br)):
        v=np.where(near,f,-9e9); i=np.unravel_index(np.argmax(v),v.shape); top=f[i]; base=np.median(f[ring]); lim=base+(top-base)*.5; n,l=cv2.connectedComponents((f>=lim).astype(np.uint8)); m=l==l[i]; far=(R>2); k=int((cv2.connectedComponents(((f>=top)&far).astype(np.uint8))[0]-1)); ys,xs=np.where(m); w=cv2.minAreaRect(np.stack([xs,ys],1).astype(np.float32))[1]
        print(f"   {name:9s} R/G {rg[i]:.2f} B/G {bg[i]:.2f} bright {br[i]:.2f} | half-size patch R/G {rg[m].mean():.2f} B/G {bg[m].mean():.2f} bright {br[m].mean():.2f}  {(max(w)+1)*.1:.1f} x {(min(w)+1)*.1:.1f} m, {m.sum()*.01:.2f} m2 | equally strong patches within 25 m: {k}")
