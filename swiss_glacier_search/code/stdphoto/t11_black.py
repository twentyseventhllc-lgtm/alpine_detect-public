import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from bands import *; import pandas as pd; cv2.setNumThreads(1); B=Bands(); rng=np.random.default_rng(1)
for y,g in B.I.groupby("year"):
    D=[]; Q=[]
    for i in g.sample(min(len(g),14),random_state=2).sort_values(["file","pos"]).index:
        b=B.get(i)
        for _ in range(4):
            r,c=int(rng.integers(0,256)),int(rng.integers(0,9744)); a=B.window(b,r,c,256,256); s=cv2.GaussianBlur(a.astype(np.float32),(0,0),1.); m=s.mean(2); d=(m<np.quantile(m,.004)); 
            if m.mean()>70 and (a.max(2)==0).mean()<.01: D.append(np.median(s[d],0)); Q.append(np.median(s.reshape(-1,3),0))
    D=np.array(D); k=D.mean(1)<np.quantile(D.mean(1),.4); u=(D.mean(1)<60)&(D.mean(1)>=np.quantile(D.mean(1),.4)); print(y,len(D),"darkest 40 % of the windows: R,G,B of their darkest places",np.median(D[k],0).round(0),"| next",np.median(D[u],0).round(0) if u.any() else "","| usual ground",np.median(Q,0).round(0))
