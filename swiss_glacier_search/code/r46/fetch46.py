"""fetch46.py LIST.csv SECONDS [THREADS]: saves the 19 x 19 m photo window of every thing of the list (columns flight, file, E, N; file = nrgb or rgb) -> work/win/FLIGHT_file/E_N.npz (middle on a 1 m grid, so that small shifts of a thing need no new window; 16 bit files: NIR, R, G kept in 8 bits, which is finer than the noise, the weak blue band in 12 bits). Finished ones are skipped, so it can be started again.
get(flight,file,E,N) -> dict(img, valid, res, E0, N1, bands, y8) from the saved file"""
from base46 import *
import cv2; cv2.setNumThreads(1); from bread import read,stat; from meas46 import std; from concurrent.futures import ThreadPoolExecutor; import threading
from nirsweep3 import K,bands; WIN=W+"win/"; HALF=9.5
def name(fl,fi,E,N): return f"{WIN}{fl}_{fi}/{int(np.floor(E))}_{int(np.floor(N))}.npz"
def pack(d,b):
    """window as read from the server -> small file content; the same for every file"""
    img,v,r=d["img"],d["valid"],d["res"]
    if r<.075: k=r/.1; img=cv2.resize(img,None,fx=k,fy=k,interpolation=cv2.INTER_AREA); v=cv2.resize(v.astype(np.uint8),(img.shape[1],img.shape[0]),interpolation=cv2.INTER_NEAREST)>0; r=.1
    return dict(enc(img),v=np.packbits(v),vs=np.array(v.shape),res=r,E0=d["E0"],N1=d["N1"],b=b)
def png(a): return cv2.imencode(".png",a,[cv2.IMWRITE_PNG_COMPRESSION,4])[1].ravel()
def enc(img):
    if img.dtype!=np.uint16: return dict(p=png(img))
    return dict(p=png(((img[...,:3].astype(np.uint32)+128)//257).astype(np.uint8)),pb=png(((np.minimum(img[...,3],65527)+8)>>4)<<4))
def dec(z):
    a=cv2.imdecode(z["p"],cv2.IMREAD_UNCHANGED)
    if "pb" not in z: return a
    return np.dstack([a.astype(np.uint16)*257,cv2.imdecode(z["pb"],cv2.IMREAD_UNCHANGED)])
def unpack(z):
    b=str(z["b"]); img=dec(z); h,w=z["vs"]; v=np.unpackbits(z["v"],count=h*w).reshape(h,w)>0; x,nb=std(img,b); return dict(img=x,valid=v,res=float(z["res"]),E0=float(z["E0"]),N1=float(z["N1"]),bands=nb,y8=b=="RGBN")
def get(fl,fi,E,N): return unpack(np.load(name(fl,fi,E,N)))
def fetch(L,lim,th=6,say=True):
    t0=time.time(); L=L.copy(); L["file"]=L.file.fillna("nrgb").replace("","nrgb"); L["f"]=[name(a,b,c,d) for a,b,c,d in zip(L.flight,L.file,L.E,L.N)]; L=L.drop_duplicates("f"); L=L[[not os.path.exists(f) for f in L.f]]; L["by"]=np.floor(L.N/51.2).astype(int); L["bx"]=np.floor(L.E/51.2).astype(int); L=L.sort_values(["flight","file","by","bx","N"]); st=dict(n=0,err=0); lk=threading.Lock()
    for a,b in L[["flight","file"]].drop_duplicates().values: os.makedirs(f"{WIN}{a}_{b}",exist_ok=True)
    def job(t):
        if time.time()-t0>lim: return
        try: e,n=np.floor(t.E)+.5,np.floor(t.N)+.5; d=read(K[t.flight][t.file],e-HALF,n-HALF,e+HALF,n+HALF); np.savez(t.f[:-4]+".tmp.npz",**pack(d,bands(t.flight,t.file))); os.replace(t.f[:-4]+".tmp.npz",t.f)
        except Exception as x:
            with lk: st["err"]+=1; print("ERR",t.flight,t.E,t.N,repr(x)[:120],flush=True)
            return
        with lk:
            st["n"]+=1
            if say and st["n"]%200==0: print(st,"of",len(L),"blocks",stat["get"],round(stat["bytes"]/1e9,2),"GB",round(time.time()-t0),"s",flush=True)
    with ThreadPoolExecutor(th) as p: list(p.map(job,list(L.itertuples())))
    print("fetched",st,"of",len(L),"missing;",round(stat["bytes"]/1e9,2),"GB",round(time.time()-t0),"s",flush=True); return st
if __name__=="__main__": fetch(pd.read_csv(sys.argv[1]),float(sys.argv[2]),int(sys.argv[3]) if len(sys.argv)>3 else 6)
