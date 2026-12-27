"""rawsheet.py NAME OUT.jpg [n=72] [skip=0] [cols=12]: contact sheet of the strongest places of the raw test cells (after rawtest.py score NAME); known real things are marked with *"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,glob,numpy as np,pandas as pd,cv2; ME=os.path.dirname(os.path.abspath(__file__)); opt=dict(a.split("=",1) for a in sys.argv[3:]); n,skip,cols=int(opt.get("n",72)),int(opt.get("skip",0)),int(opt.get("cols",12))
A=pd.read_csv(f"{ME}/out/m_{sys.argv[1]}_cells0.csv").sort_values("z",ascending=False).reset_index(drop=True); R=pd.read_csv(ME+"/real_in_testcells.csv"); B={}
for f in sorted(glob.glob(ME+"/rawtest/*.npz")):
    z=np.load(f); p=z["places"]; q=z["rgb"]
    for i in range(len(p)): B[(int(p[i,0]),int(p[i,1]),int(p[i,2]),int(round(p[i,3])),int(round(p[i,4])))]=q[i]
T=[]
for i,r in A.iloc[skip:skip+n].iterrows():
    q=B.get((int(r.year),int(r.cE),int(r.cN),int(r.row),int(r.col)))
    if q is None: q=np.zeros((96,96,3),np.uint8)
    m=max(float(np.median(q.max(2))),10.); q=np.clip(q[...,::-1].astype(np.float32)*min(140./m,3.5),0,255).astype(np.uint8); q=cv2.resize(q,(216,216),interpolation=cv2.INTER_CUBIC)
    k=R[(R.year==r.year)&(np.hypot(R.E-r.E,R.N-r.N)<R.radius)]; cv2.rectangle(q,(0,0),(118,13),(255,255,255),-1); cv2.putText(q,f"{i}{'*' if len(k) else ''} {int(r.year)} {r.z:.2f}",(2,10),0,.36,(0,0,0),1,cv2.LINE_AA)
    for a,b in (((108,0),(108,8)),((108,208),(108,215)),((0,108),(8,108)),((208,108),(215,108))): cv2.line(q,a,b,(255,0,255),1)
    T.append(cv2.copyMakeBorder(q,1,1,1,1,cv2.BORDER_CONSTANT))
    if opt.get("list"): print(i,int(r.year),r.E,r.N,round(r.z,2),len(k))
while len(T)%cols: T.append(np.zeros_like(T[0]))
cv2.imwrite(sys.argv[2],np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)]),[1,86]); print(len(A),"places")
