"""the Breithorn pieces on every photo: one row per photo, 8 m around each noted piece, plus an overview with all marks"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import json, numpy as np, cv2
from kry import read
from kscan import rgb8
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
def get(fid,E0,N0,E1,N1):
    if fid=="std2023":
        from finder import read_window
        p=read_window(2023,E0,N0,E1,N1,res=.1); return np.ascontiguousarray(p.img[...,:3]),p.res,p.transform.c,p.transform.f
    k=K[fid]
    if k["rgb"] and k["rgb"]!="None":
        d=read(k["rgb"],E0,N0,E1,N1); im=d["img"][...,:3]
        if im.dtype!=np.uint8: im=rgb8(k,d)
        return np.ascontiguousarray(im),d["res"],d["E0"],d["N1"]
    d=read(k["nrgb"],E0,N0,E1,N1); x=d["img"].astype(np.float32)[...,1:4]; hi=np.percentile(x[x>0],99.5) if (x>0).any() else 1; im=np.clip(x/hi*255,0,255).astype(np.uint8)
    return np.ascontiguousarray(im),d["res"],d["E0"],d["N1"]
def cut(fid,E,N,size,px,label):
    im,r,e0,n1=get(fid,E-size/2,N-size/2,E+size/2,N+size/2); im=cv2.resize(im[...,::-1] if fid!="std2023" else im[...,::-1],(px,px),interpolation=cv2.INTER_NEAREST if size<=10 else cv2.INTER_AREA)
    cv2.rectangle(im,(0,0),(px,22),(255,255,255),-1); cv2.putText(im,label,(4,16),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1,cv2.LINE_AA); m=int(px/size); cv2.line(im,(8,px-10),(8+m,px-10),(255,255,255),3); cv2.line(im,(8,px-10),(8+m,px-10),(0,0,0),1)
    return im
if __name__=="__main__":
    P={"kry-2023-08-21t09070000":[(2624993.2,1089847.5),(2624980.0,1089844.0),(2624997.4,1089833.2),(2624960.5,1089807.5),(2625014.9,1089861.3)],
       "std2023":[(2625001.6,1089853.2),(2625012.1,1089862.3),(2624999.8,1089837.5)],
       "kry-2024-08-20t10560000":[(2625033.4,1089879.6),(2625019.1,1089858.9),(2625016.5,1089876.3)],
       "kry-2025-09-06t10400000":[(2624977.0,1089825.3),(2625033.5,1089879.6),(2625053.0,1089902.3),(2625060.5,1089904.2),(2625015.9,1089859.6)]}
    rows=[]
    for fid,L in P.items():
        r=[cut(fid,E,N,8,400,f"{fid[4:14] if fid!='std2023' else '2023-09-07'} {E:.1f}/{N:.1f} 8 m") for E,N in L]
        while len(r)<5: r.append(np.full((400,400,3),255,np.uint8))
        rows.append(np.hstack(r))
    cv2.imwrite(S+"/search/look/brz_all.jpg",np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,92])
    r=[cut(f,2624977.0,1089825.3,s,700,f"{f[4:14]} 2624977.0/1089825.3 {s} m") for f in ("kry-2025-09-06t10400000","kry-2025-09-06t10480000") for s in (5,20)]
    r2=[cut(f,2624977.0,1089825.3,s,700,f"{f[4:14]} same coordinates {s} m") for f in ("kry-2024-08-20t10560000","kry-2023-08-21t09070000") for s in (5,20)]
    cv2.imwrite(S+"/search/look/brz_big.jpg",np.vstack([np.hstack(r),np.hstack(r2)]),[cv2.IMWRITE_JPEG_QUALITY,92]); print("ok")
