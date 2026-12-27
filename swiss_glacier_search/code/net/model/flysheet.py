"""flysheet.py OUT_%d.jpg [n=140] [start=0] [cols=10] [net=NAME]: contact sheets of the strongest places of the further cells (hardp/*.pkl), number = line in the table sorted by the number of the network; prints year, E, N"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,pickle,numpy as np,pandas as pd,cv2; cv2.setNumThreads(1); ME=os.path.dirname(os.path.abspath(__file__)); opt=dict(a.split("=") for a in sys.argv[2:]); n=int(opt.get("n",140)); s=int(opt.get("start",0)); cols=int(opt.get("cols",10)); L=[]
for f in sorted(os.listdir(ME+"/hardp")):
    if not f.endswith(".pkl") or not f.startswith(opt.get("net","")) or int(f[-7:-4])<int(opt.get("min",0)): continue
    for c in pickle.load(open(ME+"/hardp/"+f,"rb")):
        for p,j in zip(c["places"],c["jpg"]): L.append((p[4],c["year"],p[2],p[3],c["flight"],j))
L.sort(key=lambda t:-t[0]); print(len(L),"places"); Q=[]
for i,(z,y,E,N,f,j) in enumerate(L[s:s+n],s):
    q=cv2.imdecode(np.frombuffer(j,np.uint8),1)[108-50:108+50,108-50:108+50]; m=max(np.median(q.max(2)),10); q=np.clip(q.astype(np.float32)*min(130./m,3.5),0,255).astype(np.uint8); q=cv2.resize(q,(226,226),interpolation=cv2.INTER_CUBIC)
    for a,b in (((113,0),(113,9)),((113,217),(113,226)),((0,113),(9,113)),((217,113),(226,113))): cv2.line(q,a,b,(255,0,255),1)
    t=f"{i} {y} z{z:.1f}"; cv2.rectangle(q,(0,0),(6*len(t)+4,12),(255,255,255),-1); cv2.putText(q,t,(2,10),0,.34,(0,0,0),1,cv2.LINE_AA); Q.append(cv2.copyMakeBorder(q,1,1,1,1,cv2.BORDER_CONSTANT))
for k in range(0,len(Q),cols*6): q=Q[k:k+cols*6]; q+=[np.full_like(q[0],255)]*((-len(q))%cols); cv2.imwrite(sys.argv[1]%(k//(cols*6)),np.vstack([np.hstack(q[i:i+cols]) for i in range(0,len(q),cols)]),[1,86])
if opt.get("list"): [print(i,L[i][1],L[i][2],L[i][3],round(L[i][0],2),L[i][4]) for i in map(int,opt["list"].split(","))]
