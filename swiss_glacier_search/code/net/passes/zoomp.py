"""zoomp.py SET PAGE INDEX [PAGE INDEX ...] [out=FILE.jpg]: enlarged views of single tiles of the review pages: natural 4 m | strong colour 4 m | natural 16 m"""
import sys,sqlite3,numpy as np,cv2; P="/data/glacier_work/search/net/passes/"; a=[x for x in sys.argv[1:] if "=" not in x]; o=dict(x.split("=") for x in sys.argv[1:] if "=" in x); s=a[0]; q=list(map(int,a[1:])); db=sqlite3.connect(f"file:{P}pages_{s}/data.db?mode=ro",uri=True); Z=520; R=[]
for p,i in zip(q[::2],q[1::2]):
    j=db.execute("select jpg from crops where page=? and idx=?",(p,i)).fetchone()
    if j is None: print("no tile",p,i); continue
    x=cv2.imdecode(np.frombuffer(j[0],np.uint8),1).astype(np.float32); m=max(float(np.median(x[x.max(2)>0].mean(1))),8.); c=x[60:100,60:100]; nat=lambda u: np.clip(cv2.resize(u*(125./m),(Z,Z),interpolation=cv2.INTER_CUBIC),0,255).astype(np.uint8).copy()
    f=x+4; w=f.reshape(-1,3); w=w[w.max(1)>6]; g=np.median(w,0); y=np.log(f[60:100,60:100]/g); l=y.mean(2,keepdims=True); st=np.clip(cv2.resize(np.clip(np.exp(np.clip(l*1.25,-1.6,1.1)+np.clip((y-l)*2.8,-1.2,1.2))*105,0,255),(Z,Z),interpolation=cv2.INTER_CUBIC),0,255).astype(np.uint8).copy(); T=[nat(c),st,nat(x)]
    for t in T[:2]: cv2.line(t,(Z-20-Z//4,Z-14),(Z-20,Z-14),(255,0,255),3); cv2.putText(t,"1 m",(Z-18-Z//4,Z-22),0,.5,(255,0,255),1,cv2.LINE_AA)
    cv2.putText(T[0],f"page {p} tile {i}",(6,18),0,.55,(0,0,255),1,cv2.LINE_AA); R.append(np.hstack(T))
f=o.get("out",f"{P}zoom_{s}/z_{q[0]:03d}_{q[1]:02d}.jpg"); import os; os.makedirs(os.path.dirname(f),exist_ok=True); cv2.imwrite(f,np.vstack(R),[1,90]); print(f)
