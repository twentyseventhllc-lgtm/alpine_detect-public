"""zoomstd.py TAG OUT_PREFIX i,i,i...: closer look at marked things of a review (no names, no places shown): 4 m natural | 4 m strong | 16 m natural, 24 per picture"""
import sys,sqlite3,numpy as np,cv2
P="/data/glacier_work/search/stdphoto/rev/"; TAG,out=sys.argv[1:3]; I=[int(v) for v in sys.argv[3].replace(" ","").split(",") if v]; c=sqlite3.connect(f"{P}pages_{TAG}/data.db"); Z=200; TT=[]
def pic(i):
    q=c.execute("select jpg from crops where i=?",(i,)).fetchone()
    if q: return q[0]
    import pandas as pd,sqlite3 as s3
    r=pd.read_csv(f"{P}key_{TAG}.csv",usecols=["i","E","N"]).query("i==@i").iloc[0]; q=s3.connect("file:"+P+"../out/std25.crops.db?mode=ro",uri=True,timeout=60).execute("select jpg from crops where k=?",(f"{r.E:.1f}_{r.N:.1f}",)).fetchone()
    return q[0] if q else cv2.imencode(".jpg",np.full((160,160,3),90,np.uint8))[1].tobytes()
for i in I:
    b=pic(i); f=cv2.imdecode(np.frombuffer(b,np.uint8),1).astype(np.float32); w=f.reshape(-1,3); w=w[w.max(1)>6]; md=np.maximum(np.median(w,0),1); l=md.mean(); y=f/l*118*.35+f/md*118*.65; g=y.mean(2,keepdims=True); z=g+(y-g)*2.2
    u=lambda q:cv2.resize(np.clip(q,0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_CUBIC); t=np.hstack([u(y[60:100,60:100]),u(z[60:100,60:100]),u(y)]); t[:,[Z-1,2*Z-1]]=0; b_=np.full((16,3*Z,3),235,np.uint8); cv2.putText(b_,str(i),(3,13),0,.45,(0,0,0),1,cv2.LINE_AA); TT.append(cv2.copyMakeBorder(np.vstack([b_,t]),0,3,0,5,cv2.BORDER_CONSTANT))
for k in range(0,len(TT),24):
    t=TT[k:k+24]; t+=[np.zeros_like(TT[0])]*((-len(t))%4); cv2.imwrite(f"{out}_{k//24}.jpg",np.vstack([np.hstack(t[j:j+4]) for j in range(0,len(t),4)]),[1,90])
print(len(TT),"things",(len(TT)+23)//24,"pictures")
