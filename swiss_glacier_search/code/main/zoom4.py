"""zoom4.py FLIGHT E N OUT [sizes]: one place of one glacier flight at several sizes, with Sun height and shadow direction"""
import sys, datetime as dt; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read, tile
from kscan import rgb8
from strips import sun
def zoom(fid,E,N,out,sizes=(4,10,30,90),px=700,cols=2):
    f=[f for f in items(E-200,N-200,E+200,N+200) if f["id"].startswith(fid)][0]; P=[]
    for s in sizes:
        d=read(f["rgb"] or f["nrgb"],E-s/2-1,N-s/2-1,E+s/2+1,N+s/2+1); d["img"]=rgb8(f,d) if d["img"].dtype!=np.uint8 else d["img"][...,:3]; P.append(tile(d,E,N,s,px,f"{f['day']} {f['time']} {E:.1f}/{N:.1f} {s:g} m"))
    h,m=(int(v) for v in f["time"][:5].split(":")); y,mo,da=(int(v) for v in f["day"].split("-")); el,az=sun(E,N,dt.datetime(y,mo,da,h,m)); print(f["id"],"sun height",round(el,1),"shadow falls towards",round((az+180)%360,1),"shadow of 1.75 m on flat ground",round(1.75/np.tan(np.radians(el)),2))
    a=np.linspace(0,1,2)
    for p,s in zip(P,sizes):     # small arrow: where shadows fall
        b=np.radians((az+180)%360); x,y0=px-60,px-60; cv2.arrowedLine(p,(x,y0),(int(x+45*np.sin(b)),int(y0-45*np.cos(b))),(255,255,0),2,tipLength=.3)
    cv2.imwrite(out,np.vstack([np.hstack(P[i:i+cols]) for i in range(0,len(P),cols)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
if __name__=="__main__": zoom(sys.argv[1],float(sys.argv[2]),float(sys.argv[3]),sys.argv[4])
