"""1. the red piece again, its dark neighbour (0.9 m north, a separate dark blob) left out; 2. the three coloured things on the ridge, 16 July 2022"""
import sys, datetime as dt; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/tools/shadow"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read
from strips import sun
from place import ground_slope
from shadowtest import examine, picture
def test(fid,utc,rows,out,sl=None):
    E,N=rows[0][1:3]; f=[f for f in items(E-200,N-200,E+200,N+200) if f["id"].startswith(fid)][0]; d=read(f["rgb"],E-15,N-15,E+15,N+15); img=d["img"][...,:3].copy(); res=d["res"]; X=lambda e,n:((e-d["E0"])/res-.5,(d["N1"]-n)/res-.5); t=dt.datetime.fromisoformat(utc[:-1]); el,az=sun(E,N,t); b=(az+180)%360; P=[]; print(fid,"sun",round(el,1),"shadows towards",round(b,1))
    for nm,e,n,box in rows:
        ig=~d["valid"].copy()
        if box: x0,y0=X(box[0],box[3]); x1,y1=X(box[2],box[1]); ig[int(round(y0)):int(round(y1))+1,int(round(x0)):int(round(x1))+1]=True
        s=sl if sl is not None else ground_slope(e,n,b)[:2]; x,y=X(e,n); r=examine(img,res,x,y,e,n,utc=utc,slope=s[0],sigma_slope=s[1],ignore=ig,xy_error=.4); m=r["measure"]; tl=lambda h: h/(np.tan(np.radians(el))+np.tan(np.radians(s[0])))
        print(f"{nm}: {r['verdict']} | {r['reason']} | reach {float(m.get('reach',np.nan)):.2f} m, off by {float(m.get('d_shadow',np.nan)):.0f} deg; slope {s[0]:.0f}+-{s[1]:.0f}; a person of 1.75 m would throw {tl(1.75):.2f} m"); P.append(picture(img,res,m,r))
    h=max(p.shape[0] for p in P); w=max(p.shape[1] for p in P); P=[cv2.copyMakeBorder(p,0,h-p.shape[0],0,w-p.shape[1],cv2.BORDER_CONSTANT,value=(255,255,255)) for p in P]; cv2.imwrite(out,np.hstack(P)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
test("kry-2023-08-22t0911","2023-08-22T09:11:00Z",[("red, neighbour left out",2655459.55,1155822.2,(2655459.15,1155822.72,2655460.1,1155823.6)),("dark neighbour, red one left out",2655459.55,1155823.1,(2655458.0,1155821.6,2655460.1,1155822.72))],S+"/search/look/ua_shadow2.jpg",sl=(.4,4.8))
test("kry-2022-07-16t0945","2022-07-16T09:45:00Z",[("pink",2656773.2,1154686.0,None),("blue",2656775.4,1154684.45,None),("orange",2656778.6,1154683.45,None)],S+"/search/look/ua_shadow3.jpg")
