"""icenow.py: map of the ice around 2016 to 2020 (federal layer ch.swisstopo.geologie-gletschermaechtigkeit, coloured = ice), 10 m pixels, saved once as out/icenow.npz"""
import numpy as np,requests,cv2,sys,time
from concurrent.futures import ThreadPoolExecutor
L="ch.swisstopo.geologie-gletschermaechtigkeit"; H={"User-Agent":"finder/1.0"}; OUT="/data/glacier_work/search/out/icenow.npz"; R=10.; W=1000
E0,E1,N0,N1=2550000,2830000,1070000,1220000
def tile(p):
    e,n=p
    for k in range(4):
        try:
            q=requests.get("https://wms.geo.admin.ch/",params=dict(SERVICE="WMS",REQUEST="GetMap",VERSION="1.3.0",LAYERS=L,STYLES="",CRS="EPSG:2056",BBOX=f"{e},{n},{e+W*R:.0f},{n+W*R:.0f}",WIDTH=W,HEIGHT=W,FORMAT="image/png",TRANSPARENT="TRUE"),headers=H,timeout=60)
            if q.status_code==200 and "png" in q.headers.get("Content-Type",""): return e,n,cv2.imdecode(np.frombuffer(q.content,np.uint8),cv2.IMREAD_UNCHANGED)
        except Exception as x: pass
        time.sleep(1.5*(k+1))
    return e,n,None
if __name__=="__main__":
    t0=time.time(); P=[(e,n) for e in range(E0,E1,int(W*R)) for n in range(N0,N1,int(W*R))]; M=np.zeros((int((N1-N0)/R),int((E1-E0)/R)),bool); bad=0
    with ThreadPoolExecutor(6) as p:
        for e,n,a in p.map(tile,P):
            if a is None: bad+=1; print("missing",e,n); continue
            al=a[...,3]>0 if a.ndim==3 and a.shape[2]==4 else (a>0 if a.ndim==2 else a.max(2)>0); y=int((N1-(n+W*R))/R); x=int((e-E0)/R); M[y:y+W,x:x+W]=al
    np.savez_compressed(OUT,M=M,E0=E0,N1=N1,R=R); print(len(P),"tiles, missing",bad,"; ice",round(M.sum()*R*R/1e6,1),"km2",round(time.time()-t0),"s"); cv2.imwrite("/data/glacier_work/search/look/icenow.png",cv2.resize(M.astype(np.uint8)*255,None,fx=.06,fy=.06,interpolation=cv2.INTER_AREA))
def on(E,N,grow=0):
    z=np.load(OUT); M=z["M"]; 
    if grow: M=cv2.dilate(M.astype(np.uint8),np.ones((2*grow+1,)*2,np.uint8))>0
    x=((np.asarray(E)-float(z["E0"]))/float(z["R"])).astype(int); y=((float(z["N1"])-np.asarray(N))/float(z["R"])).astype(int); k=(x>=0)&(y>=0)&(x<M.shape[1])&(y<M.shape[0]); o=np.zeros(len(x),bool); o[k]=M[y[k],x[k]]; return o
