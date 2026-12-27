"""fetch_win.py SECONDS [par=4]: the 471 test windows (64 m) of the 10 cm network, now on the 25 cm photo of the nearest year -> win/ID.png (raw pixels, 640 x 640 of 10 cm), win.csv; goes on after a stop"""
import sys,time; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import pandas as pd,cv2; from concurrent.futures import ThreadPoolExecutor
lim=float(sys.argv[1]); opt=dict(a.split("=") for a in sys.argv[2:]); par=int(opt.get("par",4)); fastread.pool(par*2); os.makedirs(O+"/win",exist_ok=True); W=pd.read_csv(S+"/search/net/paint/test_windows.csv"); f=O+"/win.csv"; have=set(pd.read_csv(f).id) if os.path.exists(f) else set(); lk=threading.Lock(); t0=time.time(); n=[0,0]
if not have: open(f,"w").write("id,flight,fyear,year,E0,N1,valid\n")
def one(r):
    if r.id in have or time.time()-t0>lim: return
    try:
        E0,N1=round(r.E0,1),round(r.N1,1); y,_=href(int((E0+32)//1000),int((N1-32)//1000),int(r.year)); a,v,Y=read(E0,N1-64,E0+64,N1,0,int(r.year),2); cv2.imwrite(f"{O}/win/{r.id}.png",a[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2])
        with lk: open(f,"a").write(f"{r.id},{r.flight},{r.year},{y},{E0},{N1},{v.mean():.4f}\n"); n[0]+=1
    except Exception as x: n[1]+=1; print("ERR",r.id,repr(x)[:100],flush=True)
with ThreadPoolExecutor(par) as p: list(p.map(one,W.itertuples()))
print("END",n,round(time.time()-t0),"s"); print(pd.read_csv(f).groupby("year").size().to_dict())
