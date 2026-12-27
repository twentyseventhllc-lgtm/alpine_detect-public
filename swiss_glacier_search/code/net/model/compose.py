"""compose.py: puts a layer set (render.py) on a picture window (8 bit R,G,B) in the light, tone, sharpness and noise of that window.  Library colours, tone curves, shade and cast shadow values are those of the painters of the last rounds (paintlib.py, r46/paint/model.py)."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,json,math; S="/data/glacier_work"; ME=S+"/search/net/model"; sys.path[:0]=[ME,S+"/search/score/paint",S+"/search/r46/paint"]; sys.dont_write_bytecode=True
import numpy as np,cv2; cv2.setNumThreads(1); import paintlib as PL
from paintlib import P,KD,SKY,cloth,aged,SKIN,BOOT,DUST,KINDS,JACKET,TROUSER,HEAD,SHOE,HAND
from model import TX,TV,to_picture
NP=52; F16=65535./KD; REF=np.array([.82,.85,.85]); SKYV=np.array(SKY[1:])
class Style:
    """how a picture file shows light: tone curve (value 0..1 of the file for y = light as in the 2025 files), sharpening (strength, radius in pixels), blur (sigma in pixels), noise of smooth cloth"""
    def __init__(s,tv=TV,gain=(1.,1.,1.),sharp=(.30,1.2),sig=(.52,.52,.60),nsd=((0,.15,.3,.6,1.),(.006,.007,.012,.013,.008)),q=88):
        s.tv=np.asarray(tv,float); s.gain=np.asarray(gain,float); s.sharp=sharp; s.sig=np.asarray(sig,float); s.nsd=nsd; s.q=q; g=np.arange(0,2.001,.0005)
        s.fw=np.interp(g/F16,TX,s.tv,right=None); hi=g/F16>1; s.fw[hi]=1.+ (g[hi]/F16-1.)*.5; s.inv=np.interp(np.arange(256)/255.,s.tv,TX)*F16           # y (units of the library) for every grey level
    def light(s,img): return np.stack([s.inv[img[...,b]]*s.gain[b] for b in range(3)],-1).astype(np.float32)
    def file(s,y): return np.stack([np.interp(y[...,b]/s.gain[b],np.arange(len(s.fw))*.0005,s.fw) for b in range(3)],-1).astype(np.float32)*255.
    def sharpen(s,D):
        a,r=s.sharp; return D+a*(D-cv2.GaussianBlur(D,(0,0),r,borderType=cv2.BORDER_REPLICATE)) if a>.02 else D
    def grain(s,N,rng):
        """noise of the file for a picture N (0..255)"""
        z=cv2.GaussianBlur(rng.standard_normal(N.shape[:2]+(3,),dtype=np.float32),(0,0),.45); z=.75*z.mean(2,keepdims=True)*1.5+.45*z; z/=z.std(); return z*(np.interp(np.clip(N,0,255)/255.,*s.nsd)*255.*.8)
class Style2(Style):
    """style measured by the other painter (S/search/net/paint/styles.json) for the flight, with random spread"""
    def __init__(s,PN,fl,rng,jitter=1.2):
        q=PN.style(fl,rng,jitter); s.s=q; s.PN=PN; s.sharp=None; s.sig=np.array([1.,1.,1.08])*q["sig"]; s.nsd=(q["NL"]/255.,q["NY"]*q["nk"]/255.); s.q=95
    def sharpen(s,D):
        """sharpening as measured by the other painter: bright rims reach further than dark ones (older version of the painter: one strength, one radius)"""
        q=s.s; g=lambda r: D-cv2.GaussianBlur(D,(0,0),r,borderType=cv2.BORDER_REPLICATE)
        if "ao" not in q: return D+q["a"]*g(q["r"])
        return D+np.maximum(g(q["ro"]),0)*q["ao"]+np.minimum(g(q["ru"]),0)*np.asarray(q["au"],np.float32)
    def grain(s,N,rng): return s.PN.noise(s.s,np.clip(N,0,255).astype(np.float32)/255.,rng)*255.
    def light(s,img): return s.PN.to_light(img.astype(np.float32)/255.,s.s)
    def file(s,y): return s.PN.to_file(y,s.s)*255.
VIVID=((.60,.24,.05),(.68,.55,.10),(.10,.34,.13),(.06,.36,.42),(.28,.10,.42),(.66,.18,.34),(.62,.10,.07),(.08,.16,.48),(.75,.72,.15))
def vivid(rng): r,g,b=VIVID[rng.integers(len(VIVID))]; return np.array([(r/.85)**P*.82,(g/.85)**P*.85,(b/.85)**P*.85])*np.exp(rng.normal(0,.08))
def bone(rng): t=rng.random()*.7; R=lambda r,g,b: np.array([(r/.85)**P*.82,(g/.85)**P*.85,(b/.85)**P*.85]); return (R(.60,.55,.44)**(1/P)*(1-t)+R(.30,.22,.14)**(1/P)*t)**P
def rubble(rng): return np.clip(rng.uniform(.2,.55)*np.array([rng.normal(1.02,.05),1.,rng.normal(.95,.07)]),.05,.9)
def pic(v): return to_picture(np.asarray(v,float))[1:]                                  # library colour (NIR,R,G,B) -> R,G,B of the picture files
DUSTP=pic(DUST)
def clothing(rng,kind,main=None):
    """material -> y values (R,G,B) of cloth in full sun, as in s4_paint.py of the last round; main = kind of the clothing"""
    c=main or str(rng.choice(KINDS+("vivid",))); how=("fresh","faded","dusty")[rng.integers(3)]; cv=lambda c: vivid(rng) if c=="vivid" else pic(cloth(c,rng)); sec=c
    if rng.random()<(.5 if kind in("whole","half") else .3): sec=str(rng.choice(["dark","blue","wool"]))
    def age(v):
        f=0.
        if how=="faded": f=rng.uniform(.2,.5); b=pic(PL.BLEACH); return ((1-f)*v**(1/P)+f*b**(1/P))**P
        if how=="dusty": f=rng.uniform(.25,.6); return ((1-f)*v**(1/P)+f*(DUSTP*np.exp(rng.normal(0,.12)))**(1/P))**P
        return v
    m1,m2=age(cv(c)),age(cv(sec)); wet=rng.random()<.35
    if wet: k=rng.uniform(.55,.78,3).mean()**P; m1,m2=m1*k,m2*k
    skin=lambda: pic(SKIN(rng)); return {JACKET:m1,TROUSER:m2,HEAD:skin(),SHOE:pic(BOOT(rng)),HAND:skin() if rng.random()<.6 else cv("dark"),5:age(cv(str(rng.choice(KINDS)))),6:bone(rng),7:age(cv(str(rng.choice(["dark","blue","red","olive","vivid"])))),8:cv(str(rng.choice(["white","vivid","red","blue"]))),9:cv(str(rng.choice(["dark","vivid","white","wool"]))),10:np.array([.80,.82,.84])*rng.uniform(.75,1.05),11:rubble(rng),12:rubble(rng),13:rubble(rng)},c,how,wet
def put(F0,row,col,it,cols,st,rng,shade=None,cast=None,lm=None,phi=1.,blur=None,noise=True,tex=None):
    """F0: float32 window in file units (R,G,B 0..255), changed in place; row,col = pixel of the middle; it = layer set; cols = material -> y (3); shade = None (sun) or 3 factors of the light in open shade; cast = 3 factors of a cast shadow; lm = share of sun on the ground there (0..1 map of the patch or None)
    -> covered share (patch) and the place of the patch"""
    L=it["L"].astype(np.float32); h,w=L.shape[1:]; oy,ox=it["off"]; m=3; r0,c0=row+oy-m,col+ox-m; r1,c1=r0+h+2*m,c0+w+2*m; H,W=F0.shape[:2]
    if r0<0 or c0<0 or r1>H or c1>W: return None
    L=np.pad(L,((0,0),(m,m),(m,m))); L[0]=np.pad(it["L"][0].astype(np.float32),m,constant_values=1.); L[2]=np.pad(it["L"][2].astype(np.float32),m,constant_values=1.)
    if blur is None: blur=math.sqrt(max(float(st.sig.mean())**2-.25,0.))
    if blur>.12: L=np.stack([cv2.GaussianBlur(a,(0,0),blur,borderType=cv2.BORDER_REPLICATE) for a in L])
    A=F0[r0:r1,c0:c1]; Wy=st.light(np.clip(np.round(A),0,255).astype(np.uint8)); gl=np.median(Wy.reshape(-1,3),0); T0,T1,T2,cov=L[:4]; lmv=1. if lm is None else np.pad(lm,m+1,mode='edge')[r0-(row-NP//2)+m+1:r1-(row-NP//2)+m+1,c0-(col-NP//2)+m+1:c1-(col-NP//2)+m+1]; base=st.file(Wy); out=np.empty_like(A)
    for b in range(3):
        d=float(SKYV[b]); s=None if shade is None else float(shade[b])**(1/P); rg=min(.85*(gl[b]/(1. if shade is None else shade[b])/REF[b])**(1/P),.85); O=np.zeros(T0.shape,np.float32)
        for k,mt in enumerate(it["mats"]):
            q=4+3*k; v=cols.get(mt,cols[0])[b]; a=(max(float(v),1e-3)*phi)**(1/P); f=((1-d)*L[q]*lmv+(d+.03)*L[q+1]+rg*L[q+2]*(.35+.65*lmv)) if s is None else s*(L[q+1]+rg*L[q+2]); O+=a*f*(1. if tex is None else tex)
        T=T0-lmv*(1-float(cast[b])**(1/P))*T1 if s is None else T2
        out[...,b]=np.maximum(np.maximum(Wy[...,b],0)**(1/P)*T+O,0)**P
    D=st.file(out)-base; D[np.abs(D)<.35]=0; N=A+st.sharpen(D.astype(np.float32))
    if noise: N=N+st.grain(N,rng)*cov[...,None]
    A[:]=np.clip(N,0,255); return cov,(r0,c0,r1,c1)
def lightplace(F0,row,col,st,rng,az=None):
    """is the place in the sun or in the shade, and which numbers belong to it (rules of s4_paint.py)"""
    h=26; w=F0[row-h:row+h,col-h:col+h]; y=st.light(np.clip(cv2.GaussianBlur(w,(0,0),1.5),0,255).astype(np.uint8)); V=(y[...,0]+y[...,1])/2; c=np.s_[18:34,18:34]; vc=float(np.median(V[c])); br=float(np.median((y[...,2]/np.maximum(y[...,0],1e-3))[c])); shade=vc<.20 or (vc<.27 and br>1.25)
    if shade: sv=float(np.clip(.20*np.exp(rng.normal(0,.15)),vc/.85,max(vc/.28,vc/.85+1e-3))); return dict(shade=np.array([.975,1.03,1.32])*sv,cast=None,lm=None),vc
    lit=np.clip((V/max(vc,.25)-.45)/.2,0,1); lit=np.where(V>.42,1.,lit).astype(np.float32); lit=cv2.GaussianBlur(lit,(0,0),1.); k=float(np.clip((vc-.40)/.18,0,1)); cast=((1-k)*np.array([.28,.33,.38])+k*np.array([.41,.54,.70]))*np.exp(rng.normal(0,.12)); return dict(shade=None,cast=np.clip(cast,.1,.85),lm=lit),vc
def turn(it,k,flip):
    """layer set turned by k x 90 degrees (counter-clockwise) after an optional mirror left-right"""
    L=it["L"]; h,w=L.shape[1:]; oy,ox=it["off"]
    if flip: L=L[:,:,::-1]; ox=-(ox+w)
    for _ in range(k%4): L=np.rot90(L,1,(1,2)); oy,ox=-(ox+w),oy; h,w=w,h
    return dict(it,L=L,off=(oy,ox))
def fold(az): a=az%90; return min(a,90-a)
def match(it,az):
    """turn and mirror that bring the sun of the layer set closest to az"""
    best=None
    for flip in (0,1):
        a=-it["az"] if flip else it["az"]
        for k in range(4):
            d=abs((a-90*k-az+180)%360-180)
            if best is None or d<best[0]: best=(d,k,flip)
    return turn(it,best[1],best[2]),best[0]
