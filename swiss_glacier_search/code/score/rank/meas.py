"""meas.py: simple measurements in the raw photo window around a thing, the same code for real and painted things.
measure(d, spots) with d = dict(img uint16 NIR R G B, valid, res, E0, N1) and spots = list of (E,N,area,length,width) of the thing -> dict of numbers.
Units: brightness in parts of 70000 (white cloth in full sun about .8, debris .3-.45, open mountain shade below .2). q = NIR / mean(R,G)."""
from things import *
import cv2; cv2.setNumThreads(1); KD=70000.
def crop(d,E,N,half):
    r=d["res"]; c0=int(round((E-half-d["E0"])/r)); r0=int(round((d["N1"]-N-half)/r)); n=int(round(2*half/r)); H,W=d["img"].shape[:2]; img=np.zeros((n,n,4),d["img"].dtype); v=np.zeros((n,n),bool); y0,x0=max(r0,0),max(c0,0); y1,x1=min(r0+n,H),min(c0+n,W)
    if y1>y0 and x1>x0: img[y0-r0:y1-r0,x0-c0:x1-c0]=d["img"][y0:y1,x0:x1]; v[y0-r0:y1-r0,x0-c0:x1-c0]=d["valid"][y0:y1,x0:x1]
    return dict(img=img,valid=v,res=r,E0=d["E0"]+c0*r,N1=d["N1"]-r0*r)
def med(a,m): return np.median(a[m],0) if m.sum()>=5 else np.full(a.shape[2] if a.ndim==3 else 1,np.nan)
def measure(d,sp,E,N,half=8.):
    d=crop(d,E,N,half); r=d["res"]; v=d["valid"]; o=dict(inval=float(1-v.mean())); x=d["img"].astype(np.float32)/KD
    if v.mean()<.3: return o
    # black step of a picture strip or a hole: distance of the thing to the next pixel without picture
    dist0=cv2.distanceTransform(v.astype(np.uint8),cv2.DIST_L2,3)*r; X=((np.array([s[0] for s in sp])-d["E0"])/r-.5); Y=((d["N1"]-np.array([s[1] for s in sp]))/r-.5); iy=np.clip(np.round(Y).astype(int),0,v.shape[0]-1); ix=np.clip(np.round(X).astype(int),0,v.shape[1]-1); o["edge"]=float(min(dist0[iy,ix].min(),half))
    fill=np.median(x[v],0); x[~v]=fill; s=cv2.GaussianBlur(x,(0,0),.8*.1/r if r<.15 else .5); V=(s[...,1]+s[...,2])/2; q=s[...,0]/np.maximum(V,1e-4)
    s8=cv2.resize(q,None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA).astype(np.float32); m=s8.copy()
    for _ in range(3): m=cv2.medianBlur(m,5)
    c=q/np.maximum(cv2.resize(m,(q.shape[1],q.shape[0]),interpolation=cv2.INTER_LINEAR),1e-3)
    yy,xx=np.mgrid[:q.shape[0],:q.shape[1]]; near_=np.zeros(q.shape,bool)
    for (e,n,a,l,w),px,py in zip(sp,X,Y): near_|=np.hypot(xx-px,yy-py)*r<=max(.25,.5*l+.1)
    hot=(c>1.4)&v; n_,lb=cv2.connectedComponents(hot.astype(np.uint8),connectivity=8); ids=np.unique(lb[near_&hot]); M=np.isin(lb,ids[ids>0])&near_
    if M.sum()<4: M=near_&(c>=np.quantile(c[near_],.6))
    D=cv2.distanceTransform((~M).astype(np.uint8),cv2.DIST_L2,5)*r; R1=(D>.3)&(D<=1.)&v; R2=(D>1.)&(D<=2.)&v; EN=(D>2.)&(D<=5.)&v
    if EN.sum()<200 or R1.sum()<20: o["thin"]=1.; return o
    t,a1,a2,e_=med(s,M),med(s,R1),med(s,R2),med(s,EN); hv=np.maximum
    o.update(px=int(M.sum())*r*r,cpk=float(np.quantile(c[M],.95)),cmed=float(np.median(c[M])))
    for i,b in enumerate("NRGB"): o["t"+b]=float(t[i]); o["r"+b]=float(t[i]/hv(a1[i],1e-4)); o["u"+b]=float(a1[i]/hv(e_[i],1e-4)); o["e"+b]=float(e_[i])
    vt,v1,ve=(t[1]+t[2])/2,(a1[1]+a1[2])/2,(e_[1]+e_[2])/2; o.update(tV=float(vt),rV=float(vt/hv(v1,1e-4)),eV=float(ve),uV=float(v1/hv(ve,1e-4)),tq=float(np.median(q[M])),q1=float(np.median(q[R1])),qe=float(np.median(q[EN])))
    # the spot against dry ground: its own infrared ratio against the high end of the ratio in the surroundings (stones in water stand out against the water only, not against dry stones)
    o["q1lo"]=float(np.quantile(q[R1],.1)); o["qelo"]=float(np.quantile(q[EN],.1)); o["qehi"]=float(np.quantile(q[EN],.95)); o["tq_hi"]=o["tq"]/hv(o["qehi"],1e-3); o["tq_1hi"]=o["tq"]/hv(float(np.quantile(q[R1],.9)),1e-3)
    # brightness spread around, deep shade, water (dark in infrared while the visible is not in shade)
    o["Nlo1"]=float(np.quantile(s[...,0][R1],.1)/hv(e_[0],1e-4)); o["Vlo1"]=float(np.quantile(V[R1],.1)/hv(ve,1e-4)); o["Vhi1"]=float(np.quantile(V[R1],.9)/hv(ve,1e-4)); o["Vsd"]=float((np.quantile(V[EN],.84)-np.quantile(V[EN],.16))/2/hv(ve,1e-4)); o["qsd"]=float((np.quantile(q[EN],.84)-np.quantile(q[EN],.16))/2/hv(o["qe"],1e-4))
    sh=V<.18; wa=(q<.62*max(o["qe"],.6))&(V>.10); o["sh1"]=float(sh[R1].mean()); o["she"]=float(sh[EN].mean()); o["sh2"]=float(sh[R2].mean()); o["wa1"]=float(wa[R1].mean()); o["wa2"]=float(wa[R2].mean()); o["wae"]=float(wa[EN].mean())
    # many alike patches near by: share of pixels with contrast above 1.25 and number of patches above 1.3 (at least .04 m2) at 1-6 m, without the thing itself
    A=(D>.6)&(D<=6.)&v; o["hot"]=float((c[A]>1.25).mean()); k,_,st,_=cv2.connectedComponentsWithStats(((c>1.3)&A).astype(np.uint8),connectivity=8); ar=st[1:,4]*r*r; o["patch"]=float((ar>=.04).sum()); o["patchbig"]=float((ar>=max(.08,.4*o["px"])).sum()); o["patcharea"]=float(ar[ar>=.04].sum()); o["c99"]=float(np.quantile(c[A],.995))
    # plants: infrared over red in absolute numbers, green over red, for the thing and as the high end around it
    nr=s[...,0]/hv(s[...,1],1e-4); gr=s[...,2]/hv(s[...,1],1e-4); o["tnr"]=float(np.median(nr[M])); o["tgr"]=float(np.median(gr[M])); o["enr"]=float(np.quantile(nr[A],.95)); o["egr"]=float(np.median(gr[EN])); o["tgr_e"]=o["tgr"]/hv(o["egr"],1e-3); o["tbr_e"]=float((t[3]/hv(t[1],1e-4))/hv(e_[3]/hv(e_[1],1e-4),1e-4))
    # noise: spread of the contrast around the thing, fine grain of the picture, and the thing in units of that spread; how closed the patch is
    ca=c[A]; o["csd"]=float((np.quantile(ca,.84)-np.quantile(ca,.16))/2); o["snr"]=float((o["cmed"]-1)/hv(o["csd"],.01)); g=x[...,2]-cv2.GaussianBlur(x[...,2],(0,0),1.); gn=x[...,0]-cv2.GaussianBlur(x[...,0],(0,0),1.); o["grain"]=float(1.4826*np.median(np.abs(g[A]))/hv(ve,1e-3)); o["grainN"]=float(1.4826*np.median(np.abs(gn[A]))/hv(e_[0],1e-3))
    big=cv2.morphologyEx(M.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((5,5),np.uint8))>0; o["closed"]=float((c[big]>1.3).mean()); gx,gy=cv2.Sobel(V,cv2.CV_32F,1,0),cv2.Sobel(V,cv2.CV_32F,0,1); J=np.array([(gx*gx)[A].mean(),(gy*gy)[A].mean(),(gx*gy)[A].mean()]); o["aniso"]=float(np.hypot(J[0]-J[1],2*J[2])/hv(J[0]+J[1],1e-9))
    # colour strength of the thing against its ring
    z=np.array([o["rR"],o["rG"],o["rB"]]); o["sat"]=float((z.max()-z.min())/hv(z.max(),1e-3)); o["rmax"]=float(z.max()); o["rmin"]=float(z.min()); return o
