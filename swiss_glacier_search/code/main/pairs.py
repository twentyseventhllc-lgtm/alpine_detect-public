"""pairs.py OUT  flight:E:N ...: for each place a 4 m and a 14 m picture side by side"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read, tile
from kscan import rgb8
def pairs(out,L,sizes=(4,14),px=400,cols=3):
    P=[]
    for i,(fid,E,N) in enumerate(L):
        f=[f for f in items(E-200,N-200,E+200,N+200) if f["id"].startswith(fid)][0]; r=[]
        for s in sizes:
            d=read(f["rgb"] or f["nrgb"],E-s/2-1,N-s/2-1,E+s/2+1,N+s/2+1); d["img"]=rgb8(f,d) if d["img"].dtype!=np.uint8 else d["img"][...,:3]; r.append(tile(d,E,N,s,px,f"{i} {f['day'][2:]} {f['time'][:5]} {E:.0f}/{N:.0f}" if s==sizes[0] else f"{s} m"))
        P.append(np.hstack(r+[np.full((px,10,3),255,np.uint8)]))
    while len(P)%cols: P.append(np.full_like(P[0],255))
    cv2.imwrite(out,np.vstack([np.hstack(P[i:i+cols]) for i in range(0,len(P),cols)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
if __name__=="__main__": pairs(sys.argv[1],[(a.split(":")[0],float(a.split(":")[1]),float(a.split(":")[2])) for a in sys.argv[2:]])
