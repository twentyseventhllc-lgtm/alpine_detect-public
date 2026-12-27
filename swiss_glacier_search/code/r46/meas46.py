"""meas46.py: measurements in the raw photo window around a thing, the same code for real and painted things.
measure(d, spots, E, N, pas, hue) with d = dict(img, valid, res, E0, N1, bands): bands "NRGB" (16 bit counts NIR,R,G,B; the 8 bit files of 2026 are brought to this order and times 257 by std()) or "RGB" (0..255).
spots = list of (E,N,area,length,width) of the thing. Infrared part (names as in search/score/rank/meas.py) and colour part (names c_...)."""
from base46 import *
import cv2; cv2.setNumThreads(1); from colscan import field,to_rgb; KD=70000.
def std(img,bands):
    """any file type -> (picture, 'NRGB' or 'RGB')"""
    if bands=="RGBN": return (img[...,[3,0,1,2]].astype(np.uint16)*257),"NRGB"
    return img,bands
def rgb01(d):
    """R, G, B on the scale 0..1 of the ordinary picture file, for every file type. 8 bit files with infrared (y8) hold ordinary R, G, B"""
    x=d["img"]
    if d["bands"]=="NRGB": return (x[...,1:4].astype(np.float32)/65535.) if d.get("y8") else to_rgb(x,"NRGB")
    return x[...,:3].astype(np.float32)/255.
def crop(d,E,N,half):
    r=d["res"]; c0=int(round((E-half-d["E0"])/r)); r0=int(round((d["N1"]-N-half)/r)); n=int(round(2*half/r)); H,W_=d["img"].shape[:2]; img=np.zeros((n,n,d["img"].shape[2]),d["img"].dtype); v=np.zeros((n,n),bool); y0,x0=max(r0,0),max(c0,0); y1,x1=min(r0+n,H),min(c0+n,W_)
    if y1>y0 and x1>x0: img[y0-r0:y1-r0,x0-c0:x1-c0]=d["img"][y0:y1,x0:x1]; v[y0-r0:y1-r0,x0-c0:x1-c0]=d["valid"][y0:y1,x0:x1]
    return dict(d,img=img,valid=v,E0=d["E0"]+c0*r,N1=d["N1"]-r0*r)
def med(a,m): return np.median(a[m],0) if m.sum()>=5 else np.full(a.shape[2] if a.ndim==3 else 1,np.nan)
hv=np.maximum
def shape_of(M,r):
    k=np.argwhere(M)[:,::-1].astype(np.float32)
    if len(k)<4: return dict(sol=1.,el=1.)
    h=cv2.convexHull(k.reshape(-1,1,2)); (_,(w,l),_)=cv2.minAreaRect(k); return dict(sol=float(len(k)/hv(cv2.contourArea(h)+.5*cv2.arcLength(h,True)+1,1)),el=float((max(w,l)+1)/(min(w,l)+1)))
def geom(d,sp):
    r=d["res"]; v=d["valid"]; X=((np.array([s[0] for s in sp])-d["E0"])/r-.5); Y=((d["N1"]-np.array([s[1] for s in sp]))/r-.5); yy,xx=np.mgrid[:v.shape[0],:v.shape[1]]; nr=np.zeros(v.shape,bool)
    for (e,n,a,l,w),px,py in zip(sp,X,Y): nr|=np.hypot(xx-px,yy-py)*r<=max(.25,.5*l+.1)
    return X,Y,nr
def measure(d,sp,E,N,pas=1,hue=np.nan,half=8.):
    d=crop(d,E,N,half); v=d["valid"]; o=dict(inval=float(1-v.mean()))
    if v.mean()<.3: return o
    r=d["res"]; X,Y,nr=geom(d,sp); dist0=cv2.distanceTransform(np.pad(v,1).astype(np.uint8),cv2.DIST_L2,3)[1:-1,1:-1]*r if not v.all() else np.full(v.shape,half,np.float32); iy=np.clip(np.round(Y).astype(int),0,v.shape[0]-1); ix=np.clip(np.round(X).astype(int),0,v.shape[1]-1); o["edge"]=float(min(dist0[iy,ix].min(),half)); o["edge15"]=min(o["edge"],1.5); M=None
    if d["bands"]=="NRGB": M=infra(d,v,r,nr,pas,o)
    colour(d,v,r,nr,hue,o,M); return o
def infra(d,v,r,near_,pas,o):
    raw=d["img"].astype(np.float32); x=raw/KD; fill=np.median(x[v],0); x[~v]=fill; sg=(.8 if pas!=2 else 1.5)*.1/r; s=cv2.GaussianBlur(x,(0,0),sg); V=(s[...,1]+s[...,2])/2; q=s[...,0]/hv(V,1e-4); thr=1.4 if pas==1 else 1.25
    s8=cv2.resize(q,None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA).astype(np.float32); m=s8.copy()
    for _ in range(3): m=cv2.medianBlur(m,5)
    c=q/hv(cv2.resize(m,(q.shape[1],q.shape[0]),interpolation=cv2.INTER_LINEAR),1e-3); hot=(c>thr)&v; n_,lb=cv2.connectedComponents(hot.astype(np.uint8),connectivity=8); ids=np.unique(lb[near_&hot]); M=np.isin(lb,ids[ids>0])&near_
    if M.sum()<4: M=near_&(c>=np.quantile(c[near_],.6))
    D=cv2.distanceTransform((~M).astype(np.uint8),cv2.DIST_L2,5)*r; R1=(D>.3)&(D<=1.)&v; R2=(D>1.)&(D<=2.)&v; EN=(D>2.)&(D<=5.)&v
    if EN.sum()<200 or R1.sum()<20: o["thin"]=1.; return M
    t,a1,a2,e_=med(s,M),med(s,R1),med(s,R2),med(s,EN); o.update(px=int(M.sum())*r*r,cpk=float(np.quantile(c[M],.95)),cmed=float(np.median(c[M]))); o.update(shape_of(M,r))
    for i,b in enumerate("NRGB"): o["t"+b]=float(t[i]); o["r"+b]=float(t[i]/hv(a1[i],1e-4)); o["u"+b]=float(a1[i]/hv(e_[i],1e-4)); o["e"+b]=float(e_[i])
    vt,v1,ve=(t[1]+t[2])/2,(a1[1]+a1[2])/2,(e_[1]+e_[2])/2; o.update(tV=float(vt),rV=float(vt/hv(v1,1e-4)),eV=float(ve),uV=float(v1/hv(ve,1e-4)),tq=float(np.median(q[M])),q1=float(np.median(q[R1])),qe=float(np.median(q[EN])),tN_e=float(t[0]/hv(e_[0],1e-4)),tV_e=float(vt/hv(ve,1e-4)))
    o["q1lo"]=float(np.quantile(q[R1],.1)); o["qelo"]=float(np.quantile(q[EN],.1)); o["qehi"]=float(np.quantile(q[EN],.95)); o["tq_hi"]=o["tq"]/hv(o["qehi"],1e-3); o["tq_1hi"]=o["tq"]/hv(float(np.quantile(q[R1],.9)),1e-3)
    o["Nlo1"]=float(np.quantile(s[...,0][R1],.1)/hv(e_[0],1e-4)); o["Vlo1"]=float(np.quantile(V[R1],.1)/hv(ve,1e-4)); o["Vhi1"]=float(np.quantile(V[R1],.9)/hv(ve,1e-4)); o["Vsd"]=float((np.quantile(V[EN],.84)-np.quantile(V[EN],.16))/2/hv(ve,1e-4)); o["qsd"]=float((np.quantile(q[EN],.84)-np.quantile(q[EN],.16))/2/hv(o["qe"],1e-4))
    sh=V<.18; wa=(q<.62*max(o["qe"],.6))&(V>.10); o["sh1"]=float(sh[R1].mean()); o["she"]=float(sh[EN].mean()); o["sh2"]=float(sh[R2].mean()); o["wa1"]=float(wa[R1].mean()); o["wa2"]=float(wa[R2].mean()); o["wae"]=float(wa[EN].mean())
    A=(D>.6)&(D<=6.)&v; o["hot"]=float((c[A]>1.25).mean()); k,_,st,_=cv2.connectedComponentsWithStats(((c>1.3)&A).astype(np.uint8),connectivity=8); ar=st[1:,4]*r*r; o["patch"]=float((ar>=.04).sum()); o["patchbig"]=float((ar>=max(.08,.4*o["px"])).sum()); o["patcharea"]=float(ar[ar>=.04].sum()); o["c99"]=float(np.quantile(c[A],.995))
    n_r=s[...,0]/hv(s[...,1],1e-4); gr=s[...,2]/hv(s[...,1],1e-4); o["tnr"]=float(np.median(n_r[M])); o["tgr"]=float(np.median(gr[M])); o["enr"]=float(np.quantile(n_r[A],.95)); o["egr"]=float(np.median(gr[EN])); o["tgr_e"]=o["tgr"]/hv(o["egr"],1e-3); o["tbr_e"]=float((t[3]/hv(t[1],1e-4))/hv(e_[3]/hv(e_[1],1e-4),1e-4))
    ca=c[A]; o["csd"]=float((np.quantile(ca,.84)-np.quantile(ca,.16))/2); o["snr"]=float((o["cmed"]-1)/hv(o["csd"],.01)); big=cv2.morphologyEx(M.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0; o["closed"]=float((c[big]>1+.75*(thr-1)).mean())
    # black cut off at 0 (2024 files): share of pixels without red or green, in the thing and round it; how black the darkest third of the thing is against the ground
    b0=(raw[...,1:3].min(2)<700); o["cut0"]=float(b0[M].mean()); o["cut1"]=float(b0[R1].mean()); o["cut2"]=float(b0[R2|EN].mean()); o["Vlo"]=float(np.quantile(V[M],.3)/hv(ve,1e-4)); o["Nlo"]=float(np.quantile(s[...,0][M],.3)/hv(e_[0],1e-4))
    z=np.array([o["rR"],o["rG"],o["rB"]]); o["sat"]=float((z.max()-z.min())/hv(z.max(),1e-3)); o["rmax"]=float(z.max()); o["rmin"]=float(z.min()); o["p6"]=max(o["patch"]-6,0); o["pb4"]=max(o["patchbig"]-4,0); o["pa"]=max(o["patcharea"]-1.5,0); o["hot2"]=max(o["hot"]-.02,0); return M
def colour(d,v,r,near_,hue,o,MI=None):
    """colour of the thing against its surroundings at the same brightness (colscan.field); hue = colour direction of the finder, without it the middle colour of the infrared patch"""
    x=rgb01(d); x[~v]=np.median(x[v],0); a,b,z,y,no=field(x,v,r)
    if not hue==hue: hue=float(np.degrees(np.arctan2(np.median(b[MI]),np.median(a[MI])))) if MI is not None and MI.any() else 0.
    h=float(np.radians(hue)); p=(a*float(np.cos(h))+b*float(np.sin(h))).astype(np.float32)
    if MI is not None and MI.sum()>=4 and d.get("byir",False): M=MI
    else:
        t=float(np.quantile(p[near_&v],.9)) if (near_&v).any() else 0.; M=near_&v&(p>.5*t)
        if M.sum()<4: M=near_&(p>=np.quantile(p[near_],.6))
    D=cv2.distanceTransform((~M).astype(np.uint8),cv2.DIST_L2,5)*r; R1=(D>.25)&(D<=.9)&v; R2=(D>.9)&(D<=2.)&v; EN=(D>2.)&(D<=5.)&v; A=(D>.5)&(D<=6.)&v
    if EN.sum()<200 or R1.sum()<20: o["c_thin"]=1.; return
    s=cv2.GaussianBlur(x,(0,0),.8*.1/r); Yb=s.mean(2); t,c1,ce=med(s,M),med(s,R1),med(s,EN); pt=float(np.median(p[M])); yt,y1,ye=float(np.median(Yb[M])),float(np.median(Yb[R1])),float(np.median(Yb[EN])); P=lambda m,q: float(np.quantile(p[m],q)); hh=hv(pt,.02)
    o.update(c_p=pt,c_z=float(np.median(z[M])),c_ch=float(np.median(np.hypot(a,b)[M])),c_no=float(np.sqrt(np.median(no[M]))),c_p1=float(np.median(p[R1]))/hh,c_p2=float(np.median(p[R2]))/hh,c_p95=P(A,.95)/hh,c_p99=P(A,.995)/hh,c_same=float((p[A]>.5*hh).mean()),c_px=float(M.sum()*r*r),c_rY=yt/hv(y1,1e-3),c_uY=y1/hv(ye,1e-3),c_tYe=yt/hv(ye,1e-3))
    k,_,st,_=cv2.connectedComponentsWithStats(((p>.5*hh)&A).astype(np.uint8),connectivity=8); ar=st[1:,4]*r*r; o["c_n"]=float((ar>=.04).sum()); o["c_nb"]=float((ar>=max(.08,.4*o["c_px"])).sum()); o["c_a"]=float(ar[ar>=.04].sum()); o["c_n6"]=max(o["c_n"]-6,0); o["c_nb4"]=max(o["c_nb"]-4,0); o["c_a2"]=max(o["c_a"]-1.5,0)
    for i,q in enumerate("RGB"): o["c_r"+q]=float(t[i]/hv(c1[i],1e-3)); o["c_u"+q]=float(c1[i]/hv(ce[i],1e-3)); o["c_t"+q]=float(t[i])
    o["c_sat"]=float((t.max()-t.min())/hv(t.max(),1e-3)); o["c_esat"]=float((ce.max()-ce.min())/hv(ce.max(),1e-3)); o["c_eRG"]=float(ce[0]/hv(ce[1],1e-3)); o["c_eBG"]=float(ce[2]/hv(ce[1],1e-3)); o["c_1RG"]=float(c1[0]/hv(c1[1],1e-3)); o["c_1BG"]=float(c1[2]/hv(c1[1],1e-3)); o["c_tRG"]=float(t[0]/hv(t[1],1e-3)); o["c_tBG"]=float(t[2]/hv(t[1],1e-3))
    sh=Yb<.16; o["c_sh1"]=float(sh[R1].mean()); o["c_sh2"]=float(sh[R2].mean()); o["c_she"]=float(sh[EN].mean()); o["c_lo1"]=float(np.quantile(Yb[R1],.1)/hv(ye,1e-3)); o["c_hi1"]=float(np.quantile(Yb[R1],.9)/hv(ye,1e-3)); o["c_lo"]=float(np.quantile(Yb[M],.1)/hv(ye,1e-3)); o["c_hi"]=float(np.quantile(Yb[M],.9)/hv(ye,1e-3)); o["c_Ysd"]=float((np.quantile(Yb[EN],.84)-np.quantile(Yb[EN],.16))/2/hv(ye,1e-3))
    gx,gy=cv2.Sobel(p,cv2.CV_32F,1,0),cv2.Sobel(p,cv2.CV_32F,0,1); bd=(cv2.dilate(M.astype(np.uint8),np.ones((3,3),np.uint8))>0)&~(cv2.erode(M.astype(np.uint8),np.ones((3,3),np.uint8))>0); o["c_sharp"]=float(np.median(np.hypot(gx,gy)[bd])/8./hh); o["c_eY"]=ye; q=shape_of(M,r); o["c_sol"],o["c_el"]=q["sol"],q["el"]; th=np.radians(hue); o["c_hc"],o["c_hs"]=float(np.cos(th)),float(np.sin(th))
