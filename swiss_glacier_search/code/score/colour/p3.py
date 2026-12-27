p="/data/glacier_work/search/score/colour/colscan.py"; s=open(p).read()
i=s.index("def field("); j=s.index("def dark_noise(")
s=s[:i]+'''def field(rgb,valid,r):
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
'''+s[s.index("S1=dict("):]
s=s.replace("a,b,z,y,dt,noise=field(rgb,vi,r)","a,b,z,y,noise=field(rgb,vi,r)").replace("noise=round(float(np.median(noise[y0:y1,x0:x1])),3)","noise=round(float(np.sqrt(np.median(noise[y0:y1,x0:x1]))),3)")
s=s.replace("s=np.hypot(a,b); h=(np.degrees(np.arctan2(b,a))+360)%360;","s,h=cv2.cartToPolar(a,b,angleInDegrees=True);")
import re
s=re.sub(r"S1=dict\(.*?\)\n","",s,count=1)
open(p,"w").write(s)
