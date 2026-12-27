"""tiles.py: pictures for independent reviewers: one flight, a square cut into 25 m tiles, 4 tiles per picture, each at 4 times the photo's pixels, with coordinates at the corners"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read, tile
from kscan import rgb8
def stretch(a):
    lo,hi=np.percentile(a,.5),np.percentile(a,99.5); return np.clip((a.astype(np.float32)-lo)*255/max(20,hi-lo),0,255).astype(np.uint8)
def sheets(fid,E,N,half,name,t=25.,px=1000,kind=None):
    f=[f for f in items(E-half-150,N-half-150,E+half+150,N+half+150) if f["id"]==fid][0]; k=kind or ("rgb" if f["rgb"] else "nrgb"); C=[(e,n) for n in np.arange(N+half-t/2,N-half,-t) for e in np.arange(E-half+t/2,E+half,t)]; out=[]; nx=int(2*half/t)
    # neighbouring tiles together: blocks of 2 x 2
    for j in range(0,nx,2):
        for i in range(0,nx,2):
            R=[]
            for dj in (0,1):
                r=[]
                for di in (0,1):
                    e,n=E-half+t/2+(i+di)*t,N+half-t/2-(j+dj)*t; d=read(f[k],e-t/2-.6,n-t/2-.6,e+t/2+.6,n+t/2+.6); a=rgb8(f,d) if d["img"].dtype!=np.uint8 else d["img"][...,:3]; d["img"]=stretch(a); r.append(tile(d,e,n,t,px,f"{f['day']} centre E{e:.1f} N{n:.1f}, tile {t:.0f} m",cross=False))
                R.append(np.hstack(r))
            p=f"{S}/search/review/{name}_{j//2+1}{i//2+1}.jpg"; cv2.imwrite(p,np.vstack(R)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90]); out.append(p)
    return out
if __name__=="__main__":
    for fid,nm in (("kry-2023-08-21t09070000","brz2023"),("kry-2024-08-20t10560000","brz2024"),("kry-2025-09-06t10400000","brz2025")): print(sheets(fid,2624990,1089840,50,nm))
