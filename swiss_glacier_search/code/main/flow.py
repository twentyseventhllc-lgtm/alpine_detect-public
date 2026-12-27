"""flow.py: speed of the ice over the whole Breithorn glacier from two photos 17 days apart (21 Aug and 7 Sep 2023), then a path backwards from the red pieces: where does ice come from that is now at the foot of the icefall, and how long did it take at the present surface speed?"""
import sys, pickle; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2, pandas as pd
from kry import items
from motion import mosaic, track
box=(2624500.,1087300.,2626000.,1090300.); a=[f for f in items(2624990,1089840,2625010,1089860) if f["id"].startswith("kry-2023")][0]
import time; t0=time.time(); A,va=mosaic(a,*box); print('Aug read',round(time.time()-t0),flush=True); B,vb=mosaic(2023,*box); print('Sep read',round(time.time()-t0),flush=True); print("picture",A.shape,"Aug valid",va.mean().round(2),"Sep valid",vb.mean().round(2),flush=True); pickle.dump((box,A,va,B,vb),open(S+"/search/look/flow_pics.pkl","wb"))
P=[(e,n) for e in np.arange(box[0]+40,box[2]-40,25.) for n in np.arange(box[1]+40,box[3]-40,25.)]
t=track(A,B,box[0],box[3],P,res=.5,patch=40,reach=16,s=6.,va=va,vb=vb); t["v"]=np.hypot(t.dE,t.dN); t.to_pickle(S+"/search/out/flow_brz.pkl"); g=t[(t.match>.45)&(t.gap>.12)]; print(len(t),"patches,",len(g),"clear")
for n in range(1087400,1090300,200):
    u=g[(g.N>=n)&(g.N<n+200)]
    if len(u): print(n,len(u),"m in 17 days: median %.2f, 90 %% %.2f; per year %.0f / %.0f; direction (dE,dN) %.2f %.2f"%(u.v.median(),u.v.quantile(.9),u.v.median()*365/17.05,u.v.quantile(.9)*365/17.05,u.dE.median(),u.dN.median()))
