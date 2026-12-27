"""colscan.py: things whose COLOUR stands out from the ground round them (red, pink, orange, yellow, green, turquoise, blue, violet), for any flight, with or without infrared.
    colscan(d, bands, E0, N0, E1, N1, flight) -> table of spots with their centre inside the rectangle.  d = what fastread.read gives (with a margin of some metres), bands = "NRGB" 16 bit | "RGBN" 8 bit | "RGB"
How: 1. picture to one common scale (R, G, B like the ordinary picture file; the blue band of the 16 bit files is a difference and is put back together)
     2. every pixel is compared with its surroundings of 12 m AT THE SAME BRIGHTNESS (a straight line colour against brightness is fitted in every place: shade is bluish, wet dirt brownish), so what is left is a colour of its own
     3. that rest is divided by the colour noise of the same surroundings (coloured stone fields are noisy, so a rusty stone among rusty stones does not count): z.   s = the rest itself (0 = like the ground, 1 = very strong)
     4. spots of 0.08 to 6 m2 of one colour family; colour seams at edges (a red and a blue-green line side by side) cancel out and are dropped: net"""
import numpy as np, cv2, pandas as pd
WIN=12.; HUES=((20,"red"),(48,"orange"),(75,"yellow"),(165,"green"),(200,"turquoise"),(255,"blue"),(300,"violet"),(340,"pink"),(361,"red"))
FAM={"red":0,"pink":0,"orange":0,"yellow":1,"green":1,"turquoise":2,"blue":2,"violet":2}
def hue_name(h):
    for a,n in HUES:
        if h<a: return n
def to_rgb(img,bands):
    """R, G, B on the scale 0..1 of the ordinary picture file"""
    x=img.astype(np.float32)
    if bands=="NRGB": x=x[...,1:4]/65535.; R,G,B=x[...,0],x[...,1],x[...,2]; return np.dstack([.78*R+.27*G-.35*B,G,-.30*R+1.08*G+1.15*B]).clip(1e-3,None)      # fitted on three places of 2025 (t05_map.py), rest 0.2 to 0.8 percent
    return x[...,:3]/255.
def box(a,k): return cv2.blur(a,(k,k),borderType=cv2.BORDER_REFLECT)
def field(rgb,valid,r):
    """a, b = own colour of every pixel after the surroundings are taken out; z = strength against the local colour noise; y = brightness"""
    x=cv2.GaussianBlur(rgb,(0,0),max(.35,.8*.1/r)); y=np.maximum(cv2.transform(x,np.float32([[1/3,1/3,1/3]])),.02); den=y+.04
    A,B=cv2.split(cv2.transform(x,np.float32([[1,-.5,-.5],[0,.8660254,-.8660254]]))); A/=den; B/=den; t=cv2.log(y); H,W=y.shape
    A2,B2,t2,v2,y2=A[::2,::2],B[::2,::2],t[::2,::2],valid[::2,::2].astype(np.float32),y[::2,::2]; h2,w2=t2.shape; f=max(1,int(round(.2/r))); k=int(round(WIN/(2*f*r)))|1; size=(max(1,w2//f),max(1,h2//f))        # the surroundings are measured on every second pixel
    sm=lambda q: cv2.resize(q,size,interpolation=cv2.INTER_AREA); up=lambda q,s: cv2.resize(q,s,interpolation=cv2.INTER_LINEAR); w=v2.copy(); pr=[t2,A2,B2,t2*t2,t2*A2,t2*B2]
    for it in range(3):                                                          # second and third time without what stood out
        sw=box(sm(w),k)+1e-6; m=lambda q: box(sm(q*w),k)/sw
        mt,mA,mB,tt,tA,tB=[m(q) for q in pr]; vt=np.maximum(tt-mt*mt,0)+.003; sA,sB=(tA-mt*mA)/vt,(tB-mt*mB)/vt; oA,oB=mA-sA*mt,mB-sB*mt                       # colour = o + s * log brightness
        s_=(w2,h2); a=A2-up(oA,s_)-up(sA,s_)*t2; b=B2-up(oB,s_)-up(sB,s_)*t2; fl=.016**2; vA=m(a*a)+fl; vB=m(b*b)+fl; cv=m(a*b); D=vA*vB-cv*cv; iA,iB,iC=vB/D,vA/D,-cv/D
        if it<2:
            z2=up(iA,s_)*a*a+up(iB,s_)*b*b+2*up(iC,s_)*a*b
            if it: z2/=np.maximum(1,dark_noise(a,b,y2,valid[::2,::2],2)/up((vA+vB)/2,s_))
            w=v2*(z2<12.25)
    s_=(W,H); a=A-up(oA,s_)-up(sA,s_)*t; b=B-up(oB,s_)-up(sB,s_)*t; no=up((vA+vB)/2,s_); z=np.maximum(up(iA,s_)*a*a+up(iB,s_)*b*b+2*up(iC,s_)*a*b,0)/np.maximum(1,dark_noise(a,b,y,valid,3)/no); z=cv2.sqrt(z.astype(np.float32)); z[~valid]=0
    return a,b,z,y,no
def dark_noise(a,b,y,valid,q=3):
    """colour noise (variance) of the dark pixels of this picture by brightness: the camera noise in deep shade is strongly coloured"""
    e=np.array([.02,.04,.06,.08,.10,.125,.15,.18,.22]); yy=y[::q,::q].ravel(); k=np.flatnonzero((yy<.22)&valid[::q,::q].ravel()); yy=yy[k]; p=(a[::q,::q].ravel()[k])**2+(b[::q,::q].ravel()[k])**2; V=[]
    for lo,hi in zip(e[:-1],e[1:]): k=(yy>=lo)&(yy<hi); V.append(np.median(p[k])/1.386 if k.sum()>150 else np.nan)
    V=np.array(V); c=(e[1:]+e[:-1])/2; ok=np.isfinite(V)
    if not ok.any(): return np.zeros((1,1),np.float32)
    L=np.r_[np.interp(np.arange(0,220)/1000.,c[ok],V[ok]),np.zeros(1800)].astype(np.float32); return L[np.minimum((y*1000).astype(np.int32),2019)]
def colscan(d,bands,E0,N0,E1,N1,flight="",amin=.08,amax=6.,zlo=3.2,slo=.10,zhi=5.):
    r=d["res"]; v=d["valid"]; img=d["img"]
    if r<.075: s=r/.1; img=cv2.resize(img,None,fx=s,fy=s,interpolation=cv2.INTER_AREA); v=cv2.resize(v.astype(np.uint8),(img.shape[1],img.shape[0]),interpolation=cv2.INTER_NEAREST)>0; r=.1        # finer files: to 10 cm
    if v.mean()<.02: return pd.DataFrame()
    vi=cv2.erode(v.astype(np.uint8),np.ones((9,9),np.uint8))>0; rgb=to_rgb(img,bands); a,b,z,y,noise=field(rgb,vi,r); s,h=cv2.cartToPolar(a,b,angleInDegrees=True); nir=img[...,0 if bands=="NRGB" else 3].astype(np.float32) if "N" in bands else None; R=[]
    base=(z>zlo)&(s>slo)&vi&(y>.09); ya=y*a; yb=y*b
    fam=np.digitize(h,[48,165,300]); fam[fam==3]=0
    for g in range(3):
        n,lb,st,ce=cv2.connectedComponentsWithStats((base&(fam==g)).astype(np.uint8),8)
        for i in range(1,n):
            ar=st[i,4]*r*r
            if ar<amin or ar>amax: continue
            X=ce[i]; E,N=d["E0"]+(X[0]+.5)*r,d["N1"]-(X[1]+.5)*r
            if not(E0-15<=E<E1+15 and N0-15<=N<N1+15): continue
            y0,y1,x0,x1=st[i,1],st[i,1]+st[i,3],st[i,0],st[i,0]+st[i,2]; mm=lb[y0:y1,x0:x1]==i; zz=z[y0:y1,x0:x1][mm]; ss=s[y0:y1,x0:x1][mm]; z9=float(np.percentile(zz,90)); s9=float(np.percentile(ss,90))
            if z9<zhi or s9<.14: continue
            aa,bb=float(ya[y0:y1,x0:x1][mm].sum()),float(yb[y0:y1,x0:x1][mm].sum()); hu=float((np.degrees(np.arctan2(bb,aa))+360)%360)
            p=4; Y0,Y1,X0,X1=max(0,y0-p),y1+p,max(0,x0-p),x1+p; big=cv2.dilate(np.pad(mm.astype(np.uint8),((y0-Y0,Y1-y1),(x0-X0,X1-x1))),cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(2*p+1,2*p+1)))>0; q=ya[Y0:Y1,X0:X1]; big=big[:q.shape[0],:q.shape[1]]
            na,nb=float(q[big].sum()),float(yb[Y0:Y1,X0:X1][big].sum()); tot=np.hypot(aa,bb); net=float((na*aa+nb*bb)/tot/tot)
            ys,xs=np.nonzero(mm); (_,(ww,hh),_)=cv2.minAreaRect(np.stack([xs,ys],1).astype(np.float32)); L,W=max(ww,hh)*r+r,min(ww,hh)*r+r
            G=max(10,int(2./r)); sl=np.s_[max(0,y0-G):y1+G,max(0,x0-G):x1+G]; med=np.median(rgb[sl].reshape(-1,3),0); rel=rgb[y0:y1,x0:x1][mm].mean(0)/np.maximum(med,.01); own=rgb[y0:y1,x0:x1][mm].mean(0)
            o=dict(E=round(E,2),N=round(N,2),area=round(ar,2),length=round(L,2),width=round(W,2),z=round(z9,1),s=round(s9,3),hue=round(hu),cls=hue_name(hu),net=round(net,2),R=round(float(rel[0]),2),G=round(float(rel[1]),2),B=round(float(rel[2]),2),bright=round(float(own.mean()/max(med.mean(),.01)),2),own_r=round(float(own[0]),3),own_g=round(float(own[1]),3),own_b=round(float(own[2]),3),noise=round(float(np.sqrt(np.median(noise[y0:y1,x0:x1]))),3),clut=round(float((base[sl]).mean()),3))
            if nir is not None: nm=float(np.median(nir[sl])); o["NIR"]=round(float(nir[y0:y1,x0:x1][mm].mean()/max(nm,1)),2)
            else: o["NIR"]=np.nan
            o["flight"]=flight; R.append(o)
    return pd.DataFrame(R)
def alike(T,rad=15.):
    """n15 = other spots of the same colour (hue within 35 degrees) within 15 m that are at least 60 percent as strong; ncell = the same in the whole cell, at least 75 percent as strong;
    opp = strongest spot of a clearly different colour that touches it, as a share of its own strength (colour seams)"""
    E,N,s,h,a,L=(T[c].values.astype(np.float32) for c in ("E","N","s","hue","area","length")); n=len(T); n15=np.zeros(n,int); nc=np.zeros(n,int); opp=np.zeros(n); w=s*np.sqrt(a)
    for i in range(n):
        dh=np.abs((h-h[i]+180)%360-180); f=dh<35; d2=(E-E[i])**2+(N-N[i])**2; f[i]=False; n15[i]=int((f&(d2<rad*rad)&(s>=.6*s[i])).sum()); nc[i]=int((f&(s>=.75*s[i])).sum()); o=(dh>90)&(d2<(.7+.25*(L+L[i]))**2); opp[i]=float(w[o].max()/w[i]) if o.any() else 0.
    return n15,nc,opp
def judge(T,E0,N0,E1,N1):
    """(things, weaker spots) with the centre inside the cell"""
    if not len(T): return T,T
    T=T.copy(); T["n15"],T["ncell"],T["opp"]=alike(T); T["opp"]=T.opp.round(2); T["ownc"]=own(T); T=T[[c for c in T.columns if c!="flight"]+["flight"]]; T=T[(T.E>=E0)&(T.E<E1)&(T.N>=N0)&(T.N<N1)]
    k=keep(T); return T[k],T[~k&keep(T,WEAK)]
def own(T):
    """own colour (against pure grey) in the direction of the colour that stands out, as a share of the latter: near 0 or below = the ground is coloured, not the thing"""
    y=(T.own_r+T.own_g+T.own_b)/3+.04; a=(T.own_r-(T.own_g+T.own_b)/2)/y; b=.866*(T.own_g-T.own_b)/y; h=np.radians(T.hue); return ((a*np.cos(h)+b*np.sin(h))/T.s).round(2)
#          class      s    z   alike within 15 m, alike in the cell      (from the tuning cells of 2024, 2025, 2026 and painted cloth, t16_rules.py: about 15 things per km2)
RULE=dict(red=(.16,6.,12,40),pink=(.16,6.,12,40),orange=(.25,7.5,6,15),yellow=(.20,7.5,6,15),green=(.20,7.5,6,15),turquoise=(.22,6.5,6,12),blue=(.25,7.,6,10),violet=(.18,6.5,6,12))
WEAK=dict(red=(.15,5.5,15,60),pink=(.15,5.5,15,60),orange=(.22,7.,8,20),yellow=(.18,7.,8,20),green=(.18,7.,8,20),turquoise=(.20,6.,8,15),blue=(.22,6.5,8,15),violet=(.16,6.,8,15))         # together about 70 per km2, kept in a file of their own
PLANT=(1.35,.90)                                                            # infrared/red at least, red at most (both against the surroundings)
def keep(T,rule=None):
    """which spots count as things: strong enough for their colour, not one of many alike (rust, plants, shade gaps), bright enough to have a colour, coloured themselves and not only against coloured ground, no colour seam"""
    y=(T.own_r+T.own_g+T.own_b)/3; ok=(T.bright>=.45)&(y>=.12)&(T.net>=.4)&(T.opp<=.8)&(T.ownc>=np.where(T.cls.isin(["red","pink"]),.12,.30)); k=np.zeros(len(T),bool)
    for c,(s,z,n,m) in (rule or RULE).items(): k|=((T.cls==c)&(T.s>=s)&(T.z>=z)&(T.n15<=n)&(T.ncell<=m)).values
    if rule is None: k&=~(T.cls.isin(["red","pink"])&(T.z<12)&(T.ncell>10)).values   # faint reddish specks by the dozen = colour noise and reddish gravel
    k&=~(T.cls.isin(["blue","turquoise"])&(T.B<.65)).values                       # blue things are not as dark in blue as shade
    N=T.NIR.astype(float); nr=N/T.R.clip(lower=.05); has=N.notna()                 # infrared: plants glow in it, shade, water and ice are dark in it. CLOTH OFTEN GLOWS TOO (known pieces 1.5 to 1.9), so only dark yellow-green things go with the plants
    plant=np.where(has,T.hue.between(48,105)&(nr>=PLANT[0])&(T.R<PLANT[1])&(T.s<.8),(T.cls=="green")&(T.hue<105)&(T.s<.45)).astype(bool); shade=(has&T.cls.isin(["blue","turquoise","violet"])&(N<.65)&(T.s<.7)).values
    if rule is not None: plant=shade=np.zeros(len(T),bool)                        # the weak table keeps them all: nothing is lost through the infrared rule
    return k&ok.values&~plant&~shade
