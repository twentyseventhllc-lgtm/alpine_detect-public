"""Was the yellow patch there in 2000, 2004, 2007? Every old photo is compared with what it would show with and without the patch.
For each photo: gain and blur of its colours are fitted on the ground around (what is yellow today was yellow then), then the amount a of the patch is fitted at the place (a = 1: as today, a = 0: none).
The same fit at 400 other places of the same photo, where there is no patch, gives the scatter of a. A patch painted into the photo itself checks that the method finds it."""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]
import numpy as np, cv2, pickle
from trift_old_lib import yi
ref=pickle.load(open(S+"/search/look/trift_ref.pkl","rb")); old=pickle.load(open(S+"/search/look/trift_old.pkl","rb")); n=ref[0][1].shape[0]; c=n//2; rng=np.random.default_rng(1)
Y=np.stack([yi(r) for _,r in ref]); R=np.median(Y,0); O=np.zeros_like(R); w=3
# the patch alone: today's yellowness minus what the ground around it would have (median of a ring)
ring=np.hypot(*np.mgrid[-6:7,-6:7])>3.2; base=np.median(R[c-6:c+7,c-6:c+7][ring]); O[c-w:c+w+1,c-w:c+w+1]=np.maximum(0,R[c-w:c+w+1,c-w:c+w+1]-base-.05); print("patch on the 0.5 m grid:\n",O[c-3:c+4,c-3:c+4].round(2),"\nground beside it",base.round(3))
R0=R-O; yy,xx=np.mgrid[0:n,0:n]; edge=(xx>18)&(yy>18)&(xx<n-18)&(yy<n-18); far=np.hypot(xx-c,yy-c)>8
G=lambda a,s: cv2.GaussianBlur(a.astype(np.float32),(0,0),s) if s else a.astype(np.float32)
def fit(y,x0,y0,s,g,off=1,h=4):
    """amount of the patch at pixel (x0, y0): best over shifts of +-off pixels"""
    best=None
    for dy in range(-off,off+1):
        for dx in range(-off,off+1):
            T=G(O,s)[c-h-dy:c+h+1-dy,c-h-dx:c+h+1-dx]*g; D=(y-g*G(R0,s))[y0-h:y0+h+1,x0-h:x0+h+1]; t=T-T.mean(); d=D-D.mean(); a=(t*d).sum()/(t*t).sum(); e=((d-a*t)**2).sum()
            if best is None or e<best[1]: best=(a,e)
    return best[0]
tot=[]
for day in sorted({o[0] for o in old}):
    P=[o for o in old if o[0]==day and o[2]>.45]; y=np.mean([o[4] for o in P],0); L=np.mean([o[3].mean(2) for o in P],0); m=far&edge&(L>np.percentile(L,15)); best=None
    for s in (0.,.6,.8,1.,1.25,1.5,2.,2.5):
        a=G(R0,s)[m]; k=np.corrcoef(a,y[m])[0,1]
        if best is None or k>best[0]: best=(k,s)
    k,s=best; a=G(R0,s)[m]; g=np.cov(a,y[m])[0,1]/a.var(); 
    # gain from the yellow end only: places whose blurred reference is high
    hi=a>np.percentile(a,98); g2=(y[m][hi].mean()-np.median(y[m]))/(a[hi].mean()-np.median(a))
    # places as dark as the patch's own place
    l0=L[c-2:c+3,c-2:c+3].mean(); cand=np.argwhere(far&edge&(np.abs(cv2.blur(L.astype(np.float32),(5,5))-l0)<12)); q=cand[rng.choice(len(cand),min(400,len(cand)),replace=False)]
    for gg,nm in ((g,"gain of all ground"),(g2,"gain of the yellow ground")):
        a0=fit(y,c,c,s,gg); null=np.array([fit(y,x,yv,s,gg) for yv,x in q]); a1=fit(y+gg*G(O,s),c,c,s,gg); inj=np.array([fit(y+gg*np.roll(G(O,s),(yv-c,x-c),(0,1)),x,yv,s,gg) for yv,x in q[:150]])
        print(f"{day} {len(P)} photos, corr {k:.2f}, blur {s*.5:.2f} m, {nm} {gg:.2f}: amount at the place {a0:+.2f}; elsewhere {null.mean():+.2f} +- {null.std():.2f}; with a patch painted in elsewhere {inj.mean():+.2f} +- {inj.std():.2f}; share of painted patches that read as low as the place {np.mean(inj<=a0):.3f}, share of empty places that read as low or lower {np.mean(null<=a0):.2f}")
