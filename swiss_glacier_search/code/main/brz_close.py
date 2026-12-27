import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]
from kry import *; from kscan import rgb8
import numpy as np, cv2
F={f["id"]:f for f in items(2624800,1089700,2625200,1090000)}
def panelk(i,k,e,n,size=8,px=420,marks=()):
    f=F[i]; d=read(f[k],e-size/2-.3,n-size/2-.3,e+size/2+.3,n+size/2+.3); d["img"]=rgb8(f,d) if k=="nrgb" else d["img"]; return tile(d,e,n,size,px,f"{f['day']} {f['time']} {k} E{e:.0f} N{n:.0f}",marks=marks)
if __name__=="__main__":
    P=[]
    for e,n in ((2625033.45,1089879.6),(2625053.0,1089902.2),(2624977.1,1089825.5)):
        for i,k in (("kry-2024-08-20t10560000","rgb"),("kry-2025-09-06t10400000","rgb"),("kry-2025-09-06t10480000","nrgb")): P.append(panelk(i,k,e,n))
    cv2.imwrite(S+"/search/look/brz_2025.jpg",np.vstack([np.hstack(P[i:i+3]) for i in range(0,9,3)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
