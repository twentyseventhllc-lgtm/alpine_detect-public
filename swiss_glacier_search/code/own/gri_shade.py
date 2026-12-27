import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,datetime as dt,fastread; from nirsweep3 import K; from colscan import to_rgb; from scipy.ndimage import map_coordinates
k="kry-2025-09-06t09090000"; E,N=2667653.1,1143434.9
def sun(lat,lon,t):
    d=(t-dt.datetime(2000,1,1,12)).total_seconds()/86400; g=np.radians((357.529+.98560028*d)%360); q=(280.459+.98564736*d)%360; l=np.radians(q+1.915*np.sin(g)+.02*np.sin(2*g)); e=np.radians(23.439-.00000036*d); ra=np.arctan2(np.cos(e)*np.sin(l),np.cos(l)); dec=np.arcsin(np.sin(e)*np.sin(l)); gm=(18.697374558+24.06570982441908*d)%24; H=np.radians(gm*15+lon)-ra; la=np.radians(lat); el=np.arcsin(np.sin(la)*np.sin(dec)+np.cos(la)*np.cos(dec)*np.cos(H)); az=np.arctan2(-np.cos(dec)*np.sin(H),np.sin(dec)*np.cos(la)-np.cos(dec)*np.sin(la)*np.cos(H)); return np.degrees(az)%360,np.degrees(el)
az,el=sun(46.44,8.32,dt.datetime(2025,9,6,9,9)); az2,el2=sun(46.44,8.32,dt.datetime(2025,9,6,9,14)); print("sun azimuth %.1f elevation %.1f (5 min later %.1f %.1f)"%(az,el,az2,el2))
z=fastread.read(K[k]["dsm"],E-40,N-40,E+40,N+40,conns=3); h=z["img"][...,0].astype(float); h[(h<1000)|(h>4500)]=np.nan; h=np.where(np.isnan(h),np.nanmedian(h),h); r=z["res"]; H,W=h.shape; yy,xx=np.mgrid[0:H,0:W].astype(float)
dep=np.full(h.shape,-9.); a=np.radians(az+0)
for d in np.arange(.5,30,.25): q=map_coordinates(h,[yy-np.cos(a)*d/r,xx+np.sin(a)*d/r],order=1,mode="nearest"); dep=np.maximum(dep,q-d*np.tan(np.radians(el))-h)
cx,cy=(E-z["E0"])/r-.5,(z["N1"]-N)/r-.5
for nm,de,dn in (("dark red thing",-.6,-.1),("black thing",.5,.3)): v=map_coordinates(dep,[[cy-dn/r],[cx+de/r]],order=1)[0]; print(nm,"shade reaches up to %.2f m above the ground by the height model"%v)
d=fastread.read(K[k]["nrgb"],E-10,N-10,E+10,N+10,conns=4); t=to_rgb(d["img"],"NRGB").astype(np.float32); y=t.mean(2); r2=d["res"]; h2,w2=y.shape; Y,X=np.mgrid[0:h2,0:w2]; ee=d["E0"]+(X+.5)*r2; nn=d["N1"]-(Y+.5)*r2; dp=map_coordinates(dep,[(z["N1"]-nn)/r-.5,(ee-z["E0"])/r-.5],order=1); dark=y<.5*np.median(y[y<np.percentile(y,60)])
print("check: share of really dark pixels where the model says shade deeper than .1 m: %.2f, where it says sun: %.2f"%(dark[dp>.1].mean(),dark[dp<-.1].mean()))
v=lambda x,lo,hi:np.dstack([(np.clip((x-lo)/(hi-lo),0,1)*255).astype(np.uint8)]*3); A=cv2.resize((np.clip(t/np.median(t.reshape(-1,3),0)/2.2,0,1)**.7*255).astype(np.uint8),(600,600),interpolation=cv2.INTER_CUBIC); B=cv2.resize(cv2.applyColorMap((np.clip((dp+.5)/3,0,1)*255).astype(np.uint8),cv2.COLORMAP_VIRIDIS)[...,::-1],(600,600)); D=A.copy(); c=cv2.resize((dp>.1).astype(np.uint8),(600,600)); cn,_=cv2.findContours(c,cv2.RETR_LIST,cv2.CHAIN_APPROX_NONE); cv2.drawContours(D,cn,-1,(255,255,0),1); cv2.circle(D,(300,300),45,(255,0,255),1)
cv2.imwrite(S+"/search/own/gri_shade.jpg",np.hstack([A,D,B])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
