"""Was the yellow object there in 2000, 2004 and 2007? 21 single film photos, 50 cm pixels. Each is laid on a reference photo by its brightness pattern, then the lack of blue at the place is compared with what the object would show at that sharpness, and with the rest of the ground."""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]
import numpy as np, cv2, pickle
from archive import photos, window
from kry import flights, read
E,N=2670612.95,1169589.90; H=40.
def grid(img,res,x0,y0,h=H,g=.5):
    """picture -> 0.5 m grid centred on the object, area averaged"""
    n=int(2*h/g); k=res/g; M=np.float32([[k,0,(x0-(E-h))/g+.5*k-.5],[0,k,((N+h)-y0)/g+.5*k-.5]]); a=img.astype(np.float32)
    if res<g*.6: a=cv2.GaussianBlur(a,(0,0),.42*g/res)
    return cv2.warpAffine(a,M,(n,n),flags=cv2.INTER_LINEAR,borderMode=cv2.BORDER_REPLICATE)
def yi(a):
    """yellowness: how much blue is missing against red and green, in ln units, against the median of the ground around (15 m)"""
    a=np.maximum(a,3.); q=(np.log(a[...,0])+np.log(a[...,1]))/2-np.log(a[...,2]); m=cv2.medianBlur(q.astype(np.float32),5); big=cv2.blur(q.astype(np.float32),(31,31)); return q-big
def lum(a): l=np.log(np.maximum(a.astype(np.float32).mean(2),3.)); return l-cv2.GaussianBlur(l,(0,0),8)
ref=[]
for f in [f for f in flights(E,N) if f["rgb"]]:
    d=read(f["rgb"],E-H-3,N-H-3,E+H+3,N+H+3); ref.append((f["day"],grid(d["img"][...,:3],d["res"],d["E0"],d["N1"])))
pickle.dump(ref,open(S+"/search/look/trift_ref.pkl","wb"))
c=int(H/.5); W=24   # half window 12 m
def align(a,refs):
    best=None; la=lum(a)
    for day,r in refs:
        t=la[c-W:c+W,c-W:c+W]; s=lum(r)[c-W-12:c+W+12,c-W-12:c+W+12]; m=cv2.matchTemplate(s,t,cv2.TM_CCOEFF_NORMED); _,v,_,p=cv2.minMaxLoc(m)
        if best is None or v>best[0]: best=(v,p[0]-12,p[1]-12,day)
    return best      # the photo's content must be moved by (dx, dy) pixels to lie on the reference
out=[]
for day,r in ref:
    y=yi(r); print("reference",day,"yellowness at the object %.2f; 99.9 %% of the ground below %.2f"%(y[c-2:c+3,c-2:c+3].max(),np.percentile(y[8:-8,8:-8],99.9)))
for day,i,a in photos(E,N):
    if "_op_2056.tif" not in a: continue
    im,px,x0,y0=window(a["_op_2056.tif"],E,N,H+4); g=grid(im,px,x0,y0); v,dx,dy,rd=align(g,ref); M=np.float32([[1,0,dx],[0,1,dy]]); w=cv2.warpAffine(g,M,g.shape[1::-1],borderMode=cv2.BORDER_REPLICATE); y=yi(w); box=y[c-2:c+3,c-2:c+3]; ground=y[10:-10,10:-10]
    mx=cv2.dilate(y,np.ones((5,5))); out.append((day,i,v,w,y)); print(day,i[-7:],"match %.2f with %s, shift %.1f %.1f m | yellowness at the place max %.2f mean %.2f | share of the ground whose 2.5 m box has a higher max: %.1f %%"%(v,rd,dx*.5,-dy*.5,box.max(),y[c-1:c+2,c-1:c+2].mean(),100*(mx[10:-10,10:-10]>box.max()).mean()))
pickle.dump(out,open(S+"/search/look/trift_old.pkl","wb"))
for day in sorted({o[0] for o in out}):
    good=[o for o in out if o[0]==day and o[2]>.45]; 
    if not good: print(day,"no photo matches"); continue
    Y=np.mean([o[4] for o in good],0); mx=cv2.dilate(Y,np.ones((5,5))); b=Y[c-2:c+3,c-2:c+3].max(); print("==",day,len(good),"photos stacked: yellowness at the place %.2f, ground 99 %% %.2f, higher elsewhere in %.1f %% of boxes"%(b,np.percentile(Y[10:-10,10:-10],99),100*(mx[10:-10,10:-10]>b).mean()))
