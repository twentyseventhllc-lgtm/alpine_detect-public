"""cropsheet.py TAG OUT.jpg [n=60] [start=0] [cols=12]: contact sheet of the review things of a search run (crops of 16 m; the middle 8 m are shown), strongest first; prints number, E, N, score, flight"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,numpy as np,pandas as pd,cv2; ME=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,ME); from netsweep import crop
tag,out=sys.argv[1:3]; opt=dict(a.split("=") for a in sys.argv[3:]); n,s,cols=int(opt.get("n",60)),int(opt.get("start",0)),int(opt.get("cols",12)); T=pd.read_csv(f"{ME}/out/{tag}.csv"); T=T[T.review==1].sort_values("score",ascending=False).reset_index(drop=True); Q=[]
for i,r in T.iloc[s:s+n].iterrows():
    a=crop(tag,r.E,r.N)
    if a is None: continue
    q=a[40:120,40:120,::-1]; m=max(np.median(q.max(2)),10); q=np.clip(q.astype(np.float32)*min(130./m,3.5),0,255).astype(np.uint8); q=cv2.resize(q,(264,264),interpolation=cv2.INTER_CUBIC); t=f"{i} {r.score:.1f} n{r.n15}"; cv2.rectangle(q,(0,0),(7*len(t)+4,13),(255,255,255),-1); cv2.putText(q,t,(2,11),0,.38,(0,0,0),1,cv2.LINE_AA)
    for p in (((132,0),(132,10)),((132,254),(132,264)),((0,132),(10,132)),((254,132),(264,132))): cv2.line(q,*p,(255,0,255),1)
    Q.append(cv2.copyMakeBorder(q,1,1,1,1,cv2.BORDER_CONSTANT)); print(i,r.E,r.N,r.score,r.flight,end="; ")
if Q: Q+=[np.full_like(Q[0],255)]*((-len(Q))%cols); cv2.imwrite(out,np.vstack([np.hstack(Q[i:i+cols]) for i in range(0,len(Q),cols)]),[1,87])
