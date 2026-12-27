"""softscan.py: infrared finder with softer rules (26 Dec 2026). Same contrast as nirscan.scan (NIR / visible against the surroundings), but
   pass 1: contrast > 1.4 from 0.04 m2, no rule 'above the darkest 5 % in infrared', no rule against crowded surroundings (both only noted: low5, share)
   pass 2: only in deep shade, on a smoothed picture, contrast has to stand out from the scatter of the surroundings (z > 4)
   pass 3: only on bright even ground (snow), lower contrast, but the thing has to be darker than the snow
softscan(d, E0,N0,E1,N1, flight) -> table. d = fastread.read(...) with bands NIR,R,G,B in 16 bit (8 bit files: times 257 first)"""
import numpy as np, cv2, pandas as pd
cv2.setNumThreads(1); FULL=70000.; SMOOTH=1.5
def fields(img,v,r,sm=0.):
    x=img.astype(np.float32)
    if sm: x=cv2.GaussianBlur(x,(0,0),sm*.1/r)
    y=cv2.GaussianBlur(x,(0,0),.8*.1/r if r<.15 else .5); vis=(y[...,1]+y[...,2])/2; q=y[...,0]/np.maximum(vis,1); w0=v.astype(np.float32)
    small=cv2.resize(q*w0,None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA); w=cv2.resize(w0,None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA); s8=np.where(w>.5,small/np.maximum(w,1e-3),np.nan); s8=np.where(np.isfinite(s8),s8,np.nanmedian(s8) if np.isfinite(s8).any() else 1.).astype(np.float32); m=s8.copy()
    for _ in range(3): m=cv2.medianBlur(m,5)
    bg=cv2.resize(m,(x.shape[1],x.shape[0]),interpolation=cv2.INTER_LINEAR); c=q/np.maximum(bg,1e-3); c[~v]=1.; return x,vis,bg,c
def level(vis,v,r):
    """brightness of the ground: median over about 4 m, and its evenness (half width of the middle 68 % / median) on a grid of 0.8 m"""
    s=cv2.resize(np.where(v,vis,0).astype(np.float32),None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA); m=cv2.medianBlur(cv2.medianBlur(s,5),5); return m
def patches(c,x,vis,bg,mask,v,d,box,pas,lo,amin,amax,mean_min):
    r=d["res"]; b=(c>lo)&v&mask; n,lb,st,ce=cv2.connectedComponentsWithStats(b.astype(np.uint8),8); E0,N0,E1,N1=box; R=[]; ar=st[:,4]*r*r; I=np.nonzero((ar>=amin)&(ar<=amax))[0]; g=max(10,int(round(4./r)))
    for i in I[I>0]:
        E,N=d["E0"]+(ce[i][0]+.5)*r,d["N1"]-(ce[i][1]+.5)*r
        if not(E0<=E<E1 and N0<=N<N1): continue
        y0,y1,x0,x1=st[i,1],st[i,1]+st[i,3],st[i,0],st[i,0]+st[i,2]; mm=lb[y0:y1,x0:x1]==i; cc=c[y0:y1,x0:x1][mm]; k=float(cc.mean())
        if k<mean_min: continue
        xx=x[y0:y1,x0:x1][mm]; yy,xs=np.nonzero(mm); (_,(ww,hh),_)=cv2.minAreaRect(np.stack([xs,yy],1).astype(np.float32)); Y0,Y1,X0,X1=max(0,y0-g),y1+g,max(0,x0-g),x1+g; ring=c[Y0:Y1,X0:X1]; bgc=np.median(x[Y0:Y1:2,X0:X1:2].reshape(-1,4),0); rel=xx.mean(0)/np.maximum(bgc,1.)
        R.append((round(E,2),round(N,2),round(float(ar[i]),3),round(max(ww,hh)*r+r,2),round(min(ww,hh)*r+r,2),k,float(np.percentile(cc,95)),float((ring>1.2).mean()),*map(float,rel),float(np.median(bg[y0:y1,x0:x1])),float((bgc[1]+bgc[2])/2/FULL),float(xx[:,0].mean()),pas))
    return R
COL="E N area length width nir_r top share NIR R G B bgq ground nirabs pas".split()
def noise(c,v):
    """scatter of the contrast around 1: median of |c-1| over about 5 m, as a standard deviation"""
    a=np.where(v,np.abs(c-1),0).astype(np.float32); s=cv2.resize(a,None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA); m=cv2.medianBlur(cv2.medianBlur(s,5),5); return np.maximum(cv2.resize(m,(c.shape[1],c.shape[0]),interpolation=cv2.INTER_LINEAR)*1.2533,.01)
def softscan(d,E0,N0,E1,N1,flight,lo=1.4,amin=.04,amax=6.,shade=(SMOOTH,4.,.05),snow=(1.25,.05,.8),deep=.16,bright=.55,nirmin=.45):
    v=d["valid"]; r=d["res"]; box=(E0,N0,E1,N1); EMPTY=pd.DataFrame(columns=COL+["z","low5","flight"])
    if v.mean()<.02: return EMPTY
    x,vis,bg,c=fields(d["img"],v,r); l8=level(vis,v,r)/FULL; up=lambda a: cv2.resize(a.astype(np.uint8),(v.shape[1],v.shape[0]),interpolation=cv2.INTER_NEAREST)>0; dark=up(l8<deep)&v; sd=noise(c,v); R=[]
    def add(T,sd_):
        for t in T:                                          # z: how far the thing stands out from the scatter around it; below 3 it is noise; t[8] = NIR against the ground: below .45 only black shadows (2024 files: cut off at 0)
            j=min(max(int((t[0]-d["E0"])/r),0),v.shape[1]-1); i=min(max(int((d["N1"]-t[1])/r),0),v.shape[0]-1); z=float((t[5]-1)/sd_[i,j]); R.append((*t,z)) if z>=3 and t[7+1]>=nirmin else None
    add(patches(c,x,vis,bg,~dark,v,d,box,1,lo,amin,amax,1.45),sd); p5=float(np.percentile(x[...,0][v],5))
    if shade and dark.mean()>.002:
        X,V,B,C=fields(d["img"],v,r,shade[0]); S_=noise(C,v); add(patches(C,X,V,B,dark&((C-1)>shade[1]*S_),v,d,box,2,1.25,shade[2],amax,1.25),S_)
    if snow:
        m=up(l8>bright)&v
        if m.mean()>.002: L=cv2.resize(l8,(v.shape[1],v.shape[0]),interpolation=cv2.INTER_LINEAR)*FULL; add(patches(c,x,vis,bg,m&(vis<snow[2]*L),v,d,box,3,snow[0],snow[1],amax,snow[0]+.03),sd)
    if not R: return EMPTY
    T=pd.DataFrame(R,columns=COL+["z"]).sort_values("pas",kind="stable").reset_index(drop=True); keep=np.ones(len(T),bool); P=T[["E","N","pas"]].values       # a place found by two passes counts once (the sharper pass stays)
    for i in np.nonzero(P[:,2]>1)[0]:
        a=P[:,2]<P[i,2]; h=np.hypot(P[a,0]-P[i,0],P[a,1]-P[i,1]); keep[i]=not(len(h) and h.min()<=.4)
    T=T[keep].reset_index(drop=True); T["low5"]=T.nirabs<=p5; T["flight"]=flight; T.attrs["dark"]=float(dark[v].mean()); return T
