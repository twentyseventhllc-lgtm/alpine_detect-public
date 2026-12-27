"""How well would the old photos show the object? Compare the yellowness of the same ground in the old photos and in the flights of 2012 to 2025 (gain and noise), then predict the value at the place."""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]
import numpy as np, cv2, pickle
from trift_old_lib import yi
ref=pickle.load(open(S+"/search/look/trift_ref.pkl","rb")); old=pickle.load(open(S+"/search/look/trift_old.pkl","rb")); n=ref[0][1].shape[0]; c=n//2
yy,xx=np.mgrid[0:n,0:n]; far=np.hypot(xx-c,yy-c)>7; edge=(xx>16)&(yy>16)&(xx<n-16)&(yy<n-16)
R=np.median([yi(r) for _,r in ref],0)
for s in (0,1.0,1.6,2.4):
    B=lambda a: cv2.GaussianBlur(a.astype(np.float32),(0,0),s) if s else a.astype(np.float32)
    RR=B(R); print(f"-- blur {s*.5:.1f} m; reference at the place {RR[c-1:c+2,c-1:c+2].max():.3f}")
    for day in sorted({o[0] for o in old}):
        g=[o for o in old if o[0]==day and o[2]>.45]; Y=B(np.mean([o[4] for o in g],0)); m=far&edge
        # the darkest places are noise in both: leave them out
        L=np.mean([o[3].mean(2) for o in g],0); m&=(L>np.percentile(L,15)); a,b=RR[m],Y[m]; k=np.corrcoef(a,b)[0,1]; sl=np.polyfit(a,b,1)
        # slope from the strongest natural yellow places only (top 1 % of the reference)
        t=a>np.percentile(a,99); res=(b-np.polyval(sl,a)).std(); v=Y[c-1:c+2,c-1:c+2]; print(f"   {day}: {len(g)} photos, correlation {k:.2f}, gain {sl[0]:.2f}, the 1 % yellowest ground: reference {a[t].mean():.3f} -> old {b[t].mean():.3f} (gain {b[t].mean()/a[t].mean():.2f}); expected at the place {sl[0]*RR[c-1:c+2,c-1:c+2].max():.3f}, measured {v.max():.3f} (mean {v.mean():.3f}), scatter {res:.3f}, brightness at the place {L[c-1:c+2,c-1:c+2].mean():.0f} against {np.median(L):.0f}")
