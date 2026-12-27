"""numbers for the red thing of 18 Sept 2025: size, shadow, colour in 4 bands, against people, stones and ice on the same flights"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read
def get(fid,k,E,N,h):
    f=[f for f in items(E-100,N-100,E+100,N+100) if f["id"].startswith(fid)][0]; return f,read(f[k],E-h,N-h,E+h,N+h)
E,N=2654826.5,1155271.9
f,d=get("kry-2025-09-18t1102","rgb",E,N,3); im=d["img"].astype(int); r=d["res"]; print("RGB window",im.shape,"E0",d["E0"],"N1",d["N1"])
cx=int((E-d["E0"])/r); cy=int((d["N1"]-N)/r)
for c,t in enumerate("RGB"):
    print(t); print("\n".join(" ".join(f"{v:3d}" for v in im[y,cx-9:cx+13,c]) for y in range(cy-13,cy+9)))
f,q=get("kry-2025-09-18t1102","nrgb",E,N,3); x=q["img"].astype(int); print("NIR/100")
cx=int((E-q["E0"])/q["res"]); cy=int((q["N1"]-N)/q["res"])
for c,t in enumerate(("NIR","R","G","B")):
    print(t); print("\n".join(" ".join(f"{v//100:3d}" for v in x[y,cx-9:cx+13,c]) for y in range(cy-13,cy+9)))
