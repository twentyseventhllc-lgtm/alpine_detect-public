# one place on a 2025 infrared flight: true colour (balanced), infrared composite, single bands, NIR/R, at real pixels
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,fastread; from nirsweep3 import K; from colscan import to_rgb
out,k,E,N=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]); s=float(sys.argv[5]) if len(sys.argv)>5 else 6.; order=sys.argv[6] if len(sys.argv)>6 else "NRGB"
d=fastread.read(K[k]["nrgb"],E-40,N-40,E+40,N+40,conns=6); a=d["img"].astype(np.float32); r=d["res"]; H,W=a.shape[:2]
if order=="RGBN": a=a[...,[3,0,1,2]]*257
nir,R,G,B=[a[...,i] for i in range(4)]
rgb=to_rgb(a,"NRGB").astype(np.float32)
cx,cy=(E-d["E0"])/r,(d["N1"]-N)/r
def cut(x,w):
    h=int(round(w/2/r)); X,Y=int(round(cx)),int(round(cy)); return x[max(0,Y-h):Y+h+1,max(0,X-h):X+h+1]
def show(x,w,px=480,near=True,lo=None,hi=None):
    c=cut(x,w).astype(np.float32); 
    if lo is None: lo,hi=np.percentile(c,1),np.percentile(c,99.7)
    c=np.clip((c-lo)/(hi-lo),0,1); c=(c**.8*255).astype(np.uint8); c=cv2.resize(c,(px,px),interpolation=cv2.INTER_NEAREST if near else cv2.INTER_CUBIC)
    return c if c.ndim==3 else cv2.applyColorMap(c,cv2.COLORMAP_VIRIDIS)[...,::-1] if w<0 else cv2.cvtColor(c,cv2.COLOR_GRAY2RGB)
med=np.median(rgb.reshape(-1,3),0); bal=rgb/med
def lab(im,t):
    im=im.copy(); cv2.putText(im,t,(6,18),0,.5,(0,0,0),3,cv2.LINE_AA); cv2.putText(im,t,(6,18),0,.5,(255,255,0),1,cv2.LINE_AA); return im
def bar(im,w,m=1):
    p=im.shape[0]/w; y=im.shape[0]-10; cv2.line(im,(10,y),(10+int(m*p),y),(255,255,0),3); cv2.putText(im,"%g m"%m,(16+int(m*p),y+4),0,.45,(255,255,0),1,cv2.LINE_AA); return im
g=lambda x:np.median(cut(x,20))
comp=np.dstack([nir/g(nir),R/g(R),G/g(G)])
ratio=nir/np.maximum((R+G)/2,1); ratio/=g(ratio)
rows=[[bar(lab(show(bal,30,near=False,lo=.35,hi=1.7),"colour 30 m"),30,5),bar(lab(show(bal,10,near=False,lo=.3,hi=1.7),"colour 10 m"),10),bar(lab(show(bal,s,near=False,lo=.3,hi=1.7),"colour %g m"%s),s),bar(lab(show(bal,s,lo=.3,hi=1.7),"real pixels %g m"%s),s)],
 [bar(lab(show(comp,s,near=False,lo=.2,hi=2.),"infrared as red"),s),lab(show(nir/g(nir),s,near=False,lo=.2,hi=2.2),"near infrared"),lab(show(R/g(R),s,near=False,lo=.2,hi=1.8),"red band"),lab(show(ratio,s,near=False,lo=.6,hi=3),"infrared / visible")]]
im=np.vstack([np.hstack(x) for x in rows]); cv2.imwrite(out,im[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
# values
c=[cut(x,s) for x in (nir/g(nir),R/g(R),G/g(G),B/np.maximum(g(B),1))]; q=cut(ratio,s)
m=(q>1.45)&(c[0]>.3); n,l,st,ce=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
print(k,"ground raw NIR,R,G,B",[int(g(x)) for x in (nir,R,G,B)],"ground true R,G,B",med.round(3))
h=c[0].shape[0]//2
for i in range(1,n):
    if st[i,4]<3: continue
    w=l==i; print("  spot at dE %.1f dN %.1f  area %.2f m2 size %.1fx%.1f  ratio %.2f top %.2f  NIR %.2f R %.2f G %.2f B %.2f | NIR/R %.2f G/R %.2f raw NIR/R %.2f"%((ce[i][0]-h)*r,-(ce[i][1]-h)*r,st[i,4]*r*r,st[i,2]*r,st[i,3]*r,np.median(q[w]),q[w].max(),*[np.median(x[w]) for x in c],np.median(c[0][w]/c[1][w]),np.median(c[2][w]/c[1][w]),np.median(cut(nir,s)[w]/cut(R,s)[w])))
