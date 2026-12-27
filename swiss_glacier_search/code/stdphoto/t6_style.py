"""t6_style.py: numbers of the 25 cm photos for every year -> styles25.json: tone curves (file value against the light scale of the painter, from the same stable ground on glacier flights with known curves), sharpness (blur, sharpening) and noise. Uses fit/pairs*.pkl and the bands"""
import sys,pickle,json,glob; sys.path[:0]=["/data/glacier_work/search/stdphoto","/data/glacier_work/search/net/paint"]; import numpy as np,cv2,pandas as pd,paintnet as PN; from scipy.optimize import minimize; O="/data/glacier_work/search/stdphoto"; PN._lib(); np.set_printoptions(linewidth=200,suppress=True,precision=3)
R=pickle.load(open(O+"/fit/pairs.pkl","rb"))+pickle.load(open(O+"/fit/pairs2.pkl","rb")); n=512; w=np.hanning(n)[:,None]*np.hanning(n); fx=np.fft.fftfreq(n); q=np.hypot(*np.meshgrid(fx,fx)); ED=np.array([.008,.016,.03,.045,.06,.08,.1,.12,.14,.16,.18,.2,.225,.25,.28,.32]); ix=np.digitize(q,ED); fm=(ED[1:]+ED[:-1])/2
H=lambda r,f:1-np.exp(-2*np.pi**2*r*r*f*f); G=lambda s,f:np.exp(-2*np.pi**2*s*s*f*f)
def sp(a):
    g=np.log(a.astype(np.float32)@np.array([.299,.587,.114],np.float32)+8); o=[]
    for r in (0,512):
        for c in (0,512): b=g[r:r+n,c:c+n]; b=b-cv2.GaussianBlur(b,(0,0),25); F=np.abs(np.fft.fft2(b*w))**2; o.append(np.array([F[ix==k].mean() for k in range(1,len(ED))]))
    return np.sqrt(np.mean(o,0))
X=np.array(PN._L["styles"]["X"]); XP=np.array(PN._L["styles"]["XP"]); M={}; T={}
for r in R:
    k=r["kry"]
    if k.min(2).mean()>235 or (k.max(2)==0).mean()>.02: continue
    st=PN.style(r["flight"]); mk=G(st["sig"],fm)*(1+(st["ao"]*H(st["ro"],fm)+st["au"]*H(st["ru"],fm))/2); K=sp(k)/mk; bl=lambda a:cv2.GaussianBlur(a.astype(np.float32),(0,0),14)[8::16,8::16]/255.; kl=PN.to_light(bl(k),st)*PN.U                 # light scale X
    for y,s in r["std"].items():
        if (s.max(2)==0).mean()>.02: continue
        m=sp(s)/K; M.setdefault(y,[]).append(m/m[1:3].mean()); b=bl(s); t=[]
        bq=lambda a:cv2.GaussianBlur(a.astype(np.float32),(0,0),2.2)[4::8,4::8]/255.; kq=PN.to_light(bq(k),st)*PN.U; sq=bq(s); pr=np.linspace(.01,.99,60)
        for c in range(3):
            xq,vq=np.quantile(kq[...,c],pr),np.quantile(sq[...,c],pr); v=np.interp(XP[1:20],xq,vq,left=np.nan,right=np.nan); t.append(v)          # same ground, same shares of dark and bright places: quantiles belong together (shadows lie elsewhere at another hour)
        T.setdefault(y,[]).append(np.array(t))
print("places per year",{y:len(v) for y,v in sorted(M.items())}); OUT=dict(XP=XP.tolist(),years={})
allT=np.nanmedian(np.concatenate([np.array(v) for v in T.values()]),0)
for y in sorted(M):
    m=np.median(np.array(M[y]),0); f=lambda p: G(abs(p[0]),fm)*(1+abs(p[1])*H(abs(p[2]),fm)); g=lambda p: f(p)/f(p)[1:3].mean(); best=min((minimize(lambda p:(((np.log(g(p))-np.log(m))*np.where(fm<.26,1,.4))[1:]**2).sum()+.002*p[1]**2,(s0,1.,r0),method="Nelder-Mead",options=dict(maxiter=900)) for s0 in (1.,1.4,1.8) for r0 in (.8,1.5,2.5)),key=lambda q:q.fun); p=np.abs(best.x)
    A=np.array(T[y]); med=np.nanmedian(A,0); cnt=np.isfinite(A).sum(0); C=[]
    for c in range(3):
        d=med[c]; k=np.isfinite(d)&(cnt[c]>=6); e=np.interp(XP[1:20],XP[1:20][k],(d-allT[c])[k]) if k.sum()>2 else np.zeros(19); base=np.where(np.isfinite(allT[c]),allT[c],np.interp(XP[1:20],XP[1:20][np.isfinite(allT[c])],allT[c][np.isfinite(allT[c])])); v=base+cv2.GaussianBlur(e.reshape(1,-1),(0,0),1.5,borderType=cv2.BORDER_REPLICATE)[0]; g_=np.flatnonzero(cnt[c]>=8); i0,i1=int(g_.min()),int(g_.max()); i1=min(i1,13); v[i1:]=np.interp(XP[1:20][i1:],[XP[1:20][i1],.90,1.],[v[i1],max(.90,v[i1]+.02),.995]); j=XP[1:20]; v[:i0]=np.interp(j[:i0],[0.,j[i0]],[min(.05,v[i0]*.4),v[i0]]); lo=float(np.clip(v[0]-(v[2]-v[0])/.1*.05,.0,.10)); C.append(np.maximum.accumulate(np.r_[lo,v,max(v[-1],.995)]).round(4).tolist())
    lev=np.nanstd(np.nanmean(A-med[None],(2)),0).mean(); OUT["years"][str(y)]=dict(sig=round(p[0],3),a=round(p[1],3),r=round(p[2],3),C=C,n=len(M[y]),spreadC=round(float(lev),3)); print(y,len(M[y]),"MTF",m,"\n     fit",g(p),"sig,a,r",p.round(2),"rest",round(best.fun,4),"spread of tone",round(float(lev),3)); print("     tone R",np.array(C[0])[[1,3,6,10,14,18]],"G",np.array(C[1])[[1,3,6,10,14,18]],"B",np.array(C[2])[[1,3,6,10,14,18]])
print("X points",XP[[1,3,6,10,14,18]],"frequency",fm); json.dump(OUT,open(O+"/fit/style_tone_sharp.json","w"),indent=0)
