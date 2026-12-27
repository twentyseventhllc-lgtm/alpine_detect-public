"""The shadow test for the red piece on the Finsteraar arm of the Unteraar glacier, glacier flight of 22 Aug 2023 09:11 UTC, and for the dark things beside it"""
import sys, datetime as dt; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/tools/shadow"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read
from strips import sun
from shadowtest import examine, picture, scene_shadow_direction
E,N=2655459.5,1155822.2; f=[f for f in items(E-200,N-200,E+200,N+200) if f["id"].startswith("kry-2023-08-22t0911")][0]
# direction of shadows read in the photo itself: 800 x 800 m, averaged to 0.5 m
W=400; rows=[]; val=[]
for j in range(4):
    r=[];v=[]
    for i in range(4):
        d=read(f["rgb"],E-W+i*200,N+W-(j+1)*200,E-W+(i+1)*200,N+W-j*200); a=d["img"][...,:3]; m=d["valid"]; r.append(cv2.resize(a,(400,400),interpolation=cv2.INTER_AREA)); v.append(cv2.resize(m.astype(np.uint8),(400,400),interpolation=cv2.INTER_AREA)>0)
    rows.append(np.hstack(r)); val.append(np.hstack(v))
wide=np.vstack(rows); ok=np.vstack(val); print("wide",wide.shape,"valid",ok.mean().round(3))
s=scene_shadow_direction(wide,.5,ignore=~ok,exclude=(800,800,5)); el,az=sun(E,N,dt.datetime(2023,8,22,9,11)); print("shadows in the photo fall towards",s.get("bearing"),"+-",s.get("sigma"),s.get("reason"),"| from the flight's hour:",round((az+180)%360,1),"sun height",round(el,1))
d=read(f["rgb"],E-15,N-15,E+15,N+15); img=d["img"][...,:3].copy(); res=d["res"]; X=lambda e,n:((e-d["E0"])/res-.5,(d["N1"]-n)/res-.5); print("close",img.shape,res)
P=[]
for nm,e,n in (("red piece",2655459.55,1155822.2),("dark 1",2655464.15,1155823.05),("dark 2",2655465.05,1155824.15),("dark 3",2655465.05,1155825.1),("dark 4",2655463.55,1155825.6),("dark 5",2655462.65,1155825.45)):
    x,y=X(e,n)
    for how,kw in (("hour of the flight",dict(utc="2023-08-22T09:11:00Z")),("direction read in the photo",dict(date="2023-08-22",bearing=s.get("bearing"),bearing_sigma=s.get("sigma")))):
        try: r=examine(img,res,x,y,e,n,slope=.4,sigma_slope=4.8,ignore=~d["valid"],xy_error=.4,**kw)
        except Exception as q: print(nm,how,"ERR",repr(q)[:300]); continue
        print(f"{nm} ({how}): {r['verdict']} | {r['reason']} | {r['notes']}"); 
        if how.startswith("hour"): print("    ",{k:(round(v,2) if isinstance(v,float) else v) for k,v in r["measure"].items() if isinstance(v,(int,float,str))} if isinstance(r.get("measure"),dict) else ""); P.append(picture(img,res,r["measure"],r))
h=max(p.shape[0] for p in P); w=max(p.shape[1] for p in P); P=[cv2.copyMakeBorder(p,0,h-p.shape[0],0,w-p.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for p in P]; cv2.imwrite(S+"/search/look/ua_shadow.jpg",np.vstack([np.hstack(P[:3]),np.hstack(P[3:6])])[...,::-1] if len(P)>=6 else np.hstack(P)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
