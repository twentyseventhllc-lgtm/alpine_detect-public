"""sundir.py E N YEAR [HALF=60]: direction in which shadows fall on a countrywide photo, from the picture itself: around very dark pixels the side towards the sun is the bright boulder, the far side only normal ground"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,fastread
E,N,y=float(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]); H=float(sys.argv[4]) if len(sys.argv)>4 else 60
T=pd.read_csv(S+"/search/stdphoto/tiles.csv"); h=T[(T.tE==int(E//1000))&(T.tN==int(N//1000))&(T.year==y)].href.iloc[0]
r=fastread.read(h,E-H,N-H,E+H,N+H); im=r["img"][:3].astype(float) if r["img"].shape[0] in (3,4) else np.moveaxis(r["img"],2,0)[:3].astype(float); g=im.mean(0); px=r["res"]; g=cv2.GaussianBlur(g,(0,0),.25/px)
lo=np.percentile(g,6); med=np.median(g); m=(g<lo); print("pixel",px,"dark limit",lo,"median",med,"share",m.mean().round(3))
yy,xx=np.nonzero(m); best=[]
for a in range(0,360,10):
    t=np.radians(a); v=0
    for d in (.6,.9,1.3,1.8):
        dx,dy=d/px*np.sin(t),-d/px*np.cos(t); f=lambda s:g[np.clip(np.round(yy+s*dy).astype(int),0,g.shape[0]-1),np.clip(np.round(xx+s*dx).astype(int),0,g.shape[1]-1)]
        v+=np.mean(np.clip(f(-1)-f(1),-80,80))
    best.append((v,a))
best.sort(reverse=True); print("shadow falls towards azimuth (best first)",[(a,round(v,1)) for v,a in best[:7]])
