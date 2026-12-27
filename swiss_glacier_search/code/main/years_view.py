"""years_view.py E N size OUT [years|all] [px] [cols]: one place on every glacier flight, with the hour"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read, tile
from kscan import rgb8
def view(E,N,size,out,years=None,px=420,cols=5,marks=(),shift=None,both=False):
    P=[]
    for f in items(E-size,N-size,E+size,N+size):
        y=f["day"][:4]
        if years and y not in years: continue
        e,n=(E,N) if not shift or y not in shift else shift[y]
        for k in (("rgb","nrgb") if both else (("rgb",) if f["rgb"] else ("nrgb",))):
            if not f[k]: continue
            d=read(f[k],e-size/2-.6,n-size/2-.6,e+size/2+.6,n+size/2+.6)
            if d["valid"].mean()<.3: continue
            d["img"]=rgb8(f,d) if d["img"].dtype!=np.uint8 else d["img"][...,:3]; P.append(tile(d,e,n,size,px,f"{f['day']} {f['time']} {k}",marks=[m for m in marks if len(m)<4 or m[3]==y]))
    n=len(P)
    while len(P)%cols and len(P)>cols: P.append(np.full((px,px,3),255,np.uint8))
    cv2.imwrite(out,np.vstack([np.hstack(P[i:i+cols]) for i in range(0,len(P),cols)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92]); print(n,"pictures",out)
if __name__=="__main__":
    a=sys.argv; view(float(a[1]),float(a[2]),float(a[3]),a[4],None if len(a)<6 or a[5]=="all" else a[5].split(","),int(a[6]) if len(a)>6 else 420,int(a[7]) if len(a)>7 else 5)
