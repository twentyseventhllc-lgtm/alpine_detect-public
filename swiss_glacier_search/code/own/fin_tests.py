import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search",S+"/search/score/people"]; sys.dont_write_bytecode=True
import numpy as np,cv2,datetime as dt; from colscan import to_rgb
a=np.load(S+"/search/own/fin80.npy").astype(np.float32); r=.1; E,N=2654826.5,1155272.1; E0,N1=2654786.5,1155312.2
# 1 band registration: shift between NIR and R, G, B around the thing (sub-pixel phase correlation of high-pass pictures)
hp=lambda x:x-cv2.GaussianBlur(x,(0,0),4)
L=np.log(np.maximum(a,50)); w=slice(100,700)
for i,n in ((1,"R"),(2,"G"),(3,"B")):
    (sx,sy),q=cv2.phaseCorrelate(hp(L[w,w,0]).astype(np.float64),hp(L[w,w,i]).astype(np.float64),cv2.createHanningWindow((600,600),cv2.CV_64F)); print("shift of %s against NIR: %.2f px east %.2f px south, quality %.2f"%(n,sx,sy,q))
# 2 sun
def sun(lat,lon,t):
    d=(t-dt.datetime(2000,1,1,12)).total_seconds()/86400; g=np.radians((357.529+.98560028*d)%360); q=(280.459+.98564736*d)%360; l=np.radians(q+1.915*np.sin(g)+.02*np.sin(2*g)); e=np.radians(23.439-.00000036*d)
    ra=np.arctan2(np.cos(e)*np.sin(l),np.cos(l)); dec=np.arcsin(np.sin(e)*np.sin(l)); gm=(18.697374558+24.06570982441908*d)%24; H=np.radians(gm*15+lon)-ra; la=np.radians(lat)
    el=np.arcsin(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(H)); az=np.arctan2(-np.cos(dec)*np.sin(H),np.sin(dec)*np.cos(la)-np.cos(dec)*np.sin(la)*np.cos(H)); return np.degrees(az)%360,np.degrees(el)
for t in (dt.datetime(2025,9,18,11,2),dt.datetime(2025,9,18,11,8)): print("sun",t,"azimuth %.1f elevation %.1f"%sun(46.545,8.15,t))
# 3 strength of orange: all pixels of the 80 m window
x=to_rgb(a,"NRGB").astype(np.float32); x=cv2.GaussianBlur(x,(0,0),.8); g=np.median(x.reshape(-1,3),0); y=x/g; o=y[...,0]/np.maximum((y[...,1]+y[...,2])/2,.02); m=(o>1.35)&(y[...,0]>.5); n,l,st,ce=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8)
nir=a[...,0]/np.median(a[...,0]); print("orange places in 80 x 80 m:")
for i in sorted(range(1,n),key=lambda i:-st[i,4])[:14]:
    q=l==i; print("  dE %+.1f dN %+.1f area %.2f m2 R/(G,B) %.2f top %.2f NIR %.2f R %.2f G %.2f B %.2f"%(E0+ce[i][0]*r-E,N1-ce[i][1]*r-N,st[i,4]*r*r,np.median(o[q]),o[q].max(),np.median(nir[q]),*[np.median(y[...,c][q]) for c in range(3)]))
