"""style25.py: how the 25 cm photos show things, for the two painters, and to25(): glacier flight picture -> look of the 25 cm photo.
    st=style25(year,rng) : dictionary for paintnet.paint_window(..., year_style=st) (measured numbers of that year, moved at random)
    S25(year,rng)        : the same for compose.put (class Style2)
    to25(img,flight,year,rng) : 10 cm picture of a glacier flight -> file values, sharpness, noise and JPEG of the 25 cm photo of that year (10 cm pixels)
    half(img)            : the 20 cm overview as the files hold it (cubic reduction, JPEG 95 with halved colour)
    fid(year,rng)        : made-up flight name with a likely date and hour (the catalogue has no hours): only for the direction of the sun"""
import os,sys,json,math; O="/data/glacier_work/search/stdphoto"; S="/data/glacier_work"; sys.dont_write_bytecode=True; sys.path[:0]=[S+"/search/net/paint"]
import numpy as np,cv2,paintnet as PN
PN._lib(); T_=json.load(open(O+"/fit/style_tone_sharp.json")); XL=np.array(PN._L["styles"]["X"]); NL=np.array([30,60,90,122,160,198,235.]); NYT=np.array([3.0,3.8,2.9,2.4,2.1,1.2,.9]); NCT=np.array([1.2,1.7,1.0,.75,.55,.25,.2])      # noise (whole, grey levels) on the smoothest patches (t8_noise.py: lowest of the years, the others hold texture)
import pickle
BASE=np.array([[.02,.07,.125,.205,.285,.35,.405,.455,.505,.555,.605,.65,.70,.755,.80,.835,.865,.89,.92,.955,1.],[.025,.065,.115,.19,.275,.345,.395,.445,.49,.54,.59,.64,.685,.735,.78,.815,.85,.88,.91,.95,1.],[.025,.08,.135,.213,.29,.355,.41,.46,.505,.56,.605,.65,.695,.745,.785,.82,.855,.885,.915,.95,1.]])      # middle of 194 pairs with equal snow (t10_tone.py), ends led to black (darkest places of the photos: 25,25,30, t11_black.py) and white
BASE=BASE*.5+BASE.mean(0,keepdims=True)*.5          # half of the colour cast only
def _years():
    XP,T=pickle.load(open(O+"/fit/tone_pairs.pkl","rb")); D={}
    for y,v in T.items():
        d=np.nanmedian(np.array(v),0)-BASE[:,1:20]; d=np.where((np.isfinite(np.array(v)).sum(0)>=6)&(XP[1:20]>.12),d,np.nan); o=np.zeros((3,21))
        for c in range(3):
            q=.5*d[c]+.5*np.nanmean(d,0); k=np.isfinite(q); o[c,1:20]=np.interp(XP[1:20],np.r_[0.,XP[1:20][k],1.],np.r_[0.,q[k],0.])
        D[str(y)]=np.stack([cv2.GaussianBlur(a.reshape(1,-1),(0,0),1.5,borderType=cv2.BORDER_REPLICATE)[0] for a in o])*.6
    return XP,D
XP,DY=_years()
def _k(sg):
    q=cv2.GaussianBlur(PN._L["w"][0],(0,0),sg); return PN._gain(sg)/float(q.std())
def style25(year,rng=None,jitter=1.):
    y=str(year); y=y if y in T_["years"] else min(T_["years"],key=lambda k:abs(int(k)-int(y))); q=T_["years"][y]; C=BASE+DY.get(y,0.); sig,a,r=q["sig"],q["a"],q["r"] if q["r"]>.5 else 2.4; ns=1.0; nc=1.1; nk=1.; sat=1.
    if rng is not None:
        t=np.clip(rng.normal(0,1,8),-2,2)*jitter; X=XP; bump=np.minimum(X*3.3,1)*np.minimum((1-X)*2.2,1); C=C+(.065*t[0]+.05*rng.normal()*(X-.45)*2.2)*bump; C=C+.010*np.clip(rng.normal(0,1,(3,1)),-2,2)*bump; sig=float(np.clip(sig*math.exp(.10*t[1]),.85,1.6)); a=max(0.,a+.18*t[2]); r=r*math.exp(.12*t[3]); nk=math.exp(.3*t[4]); ns*=math.exp(.12*t[5]); nc*=math.exp(.1*t[6]); sat=math.exp(.08*t[7])
    C=np.maximum.accumulate(np.clip(C,0,1)+np.arange(C.shape[1])*1e-5,1); return dict(year="2023",y25=y,X=XL,sat=sat,sig=sig,ao=a,au=a,ci=[.51,.55,.60],cs=[.60,.61,.67],bw=[1.,1.,1.],kc=1.,ro=r,ru=r,NL=NL,NY=NYT*_k(ns),NC=NCT*_k(nc),nsig=ns,ncsig=nc,nk=nk,C=C)
def fid(year,rng):
    m,d=[(7,int(rng.integers(5,32))),(8,int(rng.integers(1,32))),(9,int(rng.integers(1,28)))][rng.integers(3)]; h=float(np.clip(rng.normal(10.6,1.7),7.3,14.8)); return f"kry-{int(year)}-{m:02d}-{d:02d}t{int(h):02d}{int(h%1*60):02d}0000"
H=lambda r,f2:1-np.exp(-2*np.pi**2*r*r*f2); G=lambda s,f2:np.exp(-2*np.pi**2*s*s*f2)
def jpeg(x,q=95): return cv2.imdecode(cv2.imencode(".jpg",x[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,q])[1],1)[...,::-1]
def to25(img,flight,year,rng=None,noise=True,jpg=True,st25=None):
    s0=PN.style(flight); s1=st25 or style25(year,rng); h,w=img.shape[:2]; y=PN.to_light(img.astype(np.float32)/255.,s0); f=PN.to_file(y,s1).astype(np.float32); p=32; f=cv2.copyMakeBorder(f,p,p+(-(h+2*p))%16,p,p+(-(w+2*p))%16,cv2.BORDER_REFLECT_101); fy,fx=np.meshgrid(np.fft.fftfreq(f.shape[0]),np.fft.rfftfreq(f.shape[1]),indexing="ij"); f2=fy**2+fx**2
    R=G(s1["sig"],f2)*(1+s1["ao"]*H(s1["ro"],f2))/(G(s0["sig"],f2)*(1+(s0["ao"]*H(s0["ro"],f2)+s0["au"]*H(s0["ru"],f2))/2)); R=np.minimum(R,1.6).astype(np.float32); o=np.stack([np.fft.irfft2(np.fft.rfft2(f[...,b])*R,s=f.shape[:2]) for b in range(3)],-1)[p:p+h,p:p+w].astype(np.float32); o=np.clip(o,0,1)
    if noise:
        r=rng or np.random.default_rng(0); N=np.zeros_like(o); 
        for a in range(0,h,400):
            for b in range(0,w,400): N[a:a+400,b:b+400]=PN.noise(s1,o[a:a+400,b:b+400],r)
        o=o+N*.75
    o=np.clip(np.round(o*255),0,255).astype(np.uint8); o[img.max(2)==0]=0; return jpeg(np.ascontiguousarray(o)) if jpg else o
KC=np.array([-.026,-.015,.150,.391,.391,.150,-.015,-.026],np.float32); KC/=KC.sum()
def half(img,jpg=True):
    f=cv2.sepFilter2D(cv2.copyMakeBorder(img.astype(np.float32),4,4,4,4,cv2.BORDER_REFLECT_101),-1,KC,KC,anchor=(3,3))[4:-4,4:-4][::2,::2]; o=np.clip(np.round(f),0,255).astype(np.uint8); return jpeg(np.ascontiguousarray(o)) if jpg else o
