"""gfs.py: winds of one analysis time (GFS, 1 degree, public archive of the US weather service) over Switzerland and its surroundings, all pressure levels, kept in cache/"""
import os,io,sys,re,time,threading; S="/data/glacier_work"; D=S+"/search/sonde"; os.makedirs(D+"/cache",exist_ok=True); sys.dont_write_bytecode=True
import numpy as np, requests
from concurrent.futures import ThreadPoolExecutor
os.environ["REQUESTS_CA_BUNDLE"]="/root/.ccr/ca-bundle.crt"; L=threading.local()
LEV=[1000,975,950,925,900,850,800,750,700,650,600,550,500,450,400,350,300,250,200,150,100,70,50,40,30,20,15,10,7,5]
LAT=np.arange(51,41.9,-1); LON=np.arange(2,17.1,1)
def ses():
    if not hasattr(L,"s"): L.s=requests.Session()
    return L.s
def get(u,rg=None,tries=5):
    for t in range(tries):
        try:
            r=ses().get(u,headers={"Range":f"bytes={rg[0]}-{rg[1]}"} if rg else {},timeout=40)
            if r.status_code in (200,206): return r.content
            if r.status_code in (403,404): return None
        except requests.RequestException: pass
        time.sleep(.5*2**t)
    return None
def decode(b):
    import rasterio
    from rasterio.io import MemoryFile
    with MemoryFile(b,ext=".grib2") as m, m.open() as r:
        a=r.read(1); t=r.transform; out=np.empty((len(LAT),len(LON)),np.float32)
        for i,la in enumerate(LAT):
            for j,lo in enumerate(LON):
                x=lo if t.c>=-1 else (lo if lo<180 else lo-360); out[i,j]=a[int(np.floor((la-t.f)/t.e)),int(np.floor((x-t.c)/t.a))]
    return out
def one(day,hh):
    f=f"{D}/cache/{day}{hh}.npz"
    if os.path.exists(f): return f
    for base in ("https://noaa-gfs-bdp-pds.s3.amazonaws.com","https://storage.googleapis.com/global-forecast-system"):
        u=f"{base}/gfs.{day}/{hh}/atmos/gfs.t{hh}z.pgrb2.1p00.anl"; i=get(u+".idx")
        if not i: continue
        l=[x.split(":") for x in i.decode().splitlines()]; st=[int(x[1]) for x in l]; W=np.full((2,len(LEV),len(LAT),len(LON)),np.nan,np.float32); ok=True
        for k,p in enumerate(LEV):
            for c,v in enumerate(("UGRD","VGRD")):
                n=next((n for n,x in enumerate(l) if x[3]==v and x[4]==f"{p} mb"),None)
                if n is None: ok=False; break
                b=get(u,(st[n],(st[n+1]-1) if n+1<len(st) else st[n]+2_000_000))
                if b is None: ok=False; break
                W[c,k]=decode(b)
            if not ok: break
        if ok: np.savez(f,W=W); return f
    return None
if __name__=="__main__":
    t=time.time(); f=one("20240821","12"); W=np.load(f)["W"]; print(f,round(time.time()-t,1),"s",W.shape); i=list(LAT).index(47); j=list(LON).index(7)
    for k,p in enumerate(LEV): print(p,np.round(W[:,k,i,j],1),end="; ")
