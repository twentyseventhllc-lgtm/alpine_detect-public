import sys; sys.path.insert(0,"/data/glacier_work/search"); import tifffile,fastread,pandas as pd,numpy as np,time,cv2
T=pd.read_csv("/data/glacier_work/search/stdphoto/tiles.csv").sort_values("year")
def qt(p):
    j=p.jpegtables; 
    if j is None: return None
    i=0; Q=[]
    while True:
        i=j.find(b"\xff\xdb",i)
        if i<0: break
        n=j[i+2]*256+j[i+3]; d=j[i+4:i+2+n]; k=0
        while k<len(d): pq=d[k]>>4; t=np.frombuffer(d[k+1:k+65],np.uint8); Q.append((d[k]&15,t[:8].tolist(),int(t.sum()))); k+=65
        i+=2+n
    return Q
for y in (2017,2019,2020,2021,2022,2023,2024,2025):
    q=T[T.year==y]; u=q.iloc[len(q)//3].href; t=tifffile.TiffFile(fastread.Remote(u)); g=t.pages[0].tags; print(y,u[-28:]); print("   nodata",g["GDAL_NODATA"].value if "GDAL_NODATA" in g else None,"| meta",str(g["GDAL_METADATA"].value)[:200] if "GDAL_METADATA" in g else None,"| date",g["DateTime"].value if "DateTime" in g else None,"|",[x.name for x in g][:40])
    for i in (0,1,2): print("   level",i,qt(t.pages[i]))
# overview against own mean
u=T[T.year==2023].iloc[700].href; t=tifffile.TiffFile(fastread.Remote(u)); P=t.pages; c=fastread.pool(8); t0=time.time(); a=fastread.window(u,P[0],4096,4096,2048,2048,8); t1=time.time(); b=fastread.window(u,P[1],2048,2048,1024,1024,8); t2=time.time(); print("read 205 m square: 10 cm",round(t1-t0,2),"s, 20 cm",round(t2-t1,2),"s"); m=cv2.resize(a,(1024,1024),interpolation=cv2.INTER_AREA).astype(float); n=a[::2,::2].astype(float); f=cv2.resize(a,(1024,1024),interpolation=cv2.INTER_CUBIC).astype(float); L=lambda x:x@np.array([.299,.587,.114]); print("overview - mean 2x2: rms brightness",np.sqrt(((L(b.astype(float))-L(m))**2).mean()).round(2),"nearest",np.sqrt(((L(b.astype(float))-L(n))**2).mean()).round(2),"cubic",np.sqrt(((L(b.astype(float))-L(f))**2).mean()).round(2),"std",L(b.astype(float)).std().round(1))
for dy in (0,1):
    for dx in (0,1): n=a[dy::2,dx::2].astype(float); print("nearest",dy,dx,np.sqrt(((L(b.astype(float))-L(n))**2).mean()).round(2))
