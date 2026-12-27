# follow the ice of the Finsteraar thing back year by year; clear patches only; then draw the expected place in every year
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,fastread,pickle; from motion import track; from nirsweep3 import K; from colscan import to_rgb; from concurrent.futures import ThreadPoolExecutor
E,N=2654826.5,1155272.1; H=150.; res=.25
Y=["kry-2025-09-18t11020000","kry-2024-08-22t08420000","kry-2023-08-22t09110000","kry-2022-08-23t10570000","kry-2022-07-16t09450000","kry-2021-08-20t10390000","kry-2020-09-13t10590000"]
CE={Y[0]:(0,0)}; off={k:(-24*i*.71,-24*i*.71) for i,k in enumerate(Y)}
def load(k):
    s=H+30; e,n=E-60,N-60; kind="rgb"; d=fastread.read(K[k][kind],e-s-40,n-s-40,e+s+60,n+s+60,conns=4); return k,d
with ThreadPoolExecutor(3) as x: D=dict(x.map(load,Y))
pickle.dump({k:(v["img"],v["valid"],v["res"],v["E0"],v["N1"]) for k,v in D.items()},open(S+"/search/own/fin_back.pkl","wb"))
box=(E-60-H-60,N-60-H-60,E-60+H+70,N-60+H+70)
def gr(d):
    g=d["img"][...,:3].astype(np.float32).mean(2); r0=d["res"]; k=r0/res; w,h=int(round((box[2]-box[0])/res)),int(round((box[3]-box[1])/res)); M=np.float32([[k,0,(d["E0"]-box[0])/res+.5*k-.5],[0,k,(box[3]-d["N1"])/res+.5*k-.5]]); g=cv2.GaussianBlur(g,(0,0),.45*res/r0) if r0<res*.8 else g; return cv2.warpAffine(g,M,(w,h)),cv2.warpAffine(d["valid"].astype(np.uint8),M,(w,h),flags=cv2.INTER_NEAREST)>0
G={k:gr(d) for k,d in D.items()}
pos=np.array([E,N]); R=[(Y[0],*pos)]
for a,b in zip(Y[:-1],Y[1:]):
    yr=(pd.Timestamp(a[4:14])-pd.Timestamp(b[4:14])).days/365.25; P=[(pos[0]+i,pos[1]+j) for i in range(-60,61,12) for j in range(-60,61,12)]; best=None
    for patch,reach in ((24,45*yr+4),(36,45*yr+4),(50,45*yr+4)):
        t=track(G[a][0],G[b][0],box[0],box[3],P,res=res,patch=patch,reach=reach,s=3.,va=G[a][1],vb=G[b][1])
        if not len(t): continue
        g=t[(t.match>.25)&(t.gap>.05)]; 
        if len(g)>=4:
            m=g[["dE","dN"]].median(); k=g[np.hypot(g.dE-m.dE,g.dN-m.dN)<3.5]; sc=len(k)/len(t)
            if best is None or sc>best[0]: best=(sc,patch,len(k),len(t),k[["dE","dN"]].median().round(2).to_list(),k[["dE","dN"]].std().round(2).to_list(),round(k.match.median(),2))
    print(a[4:14],"->",b[4:14],"%.2f years"%yr,best)
    if best is None: break
    pos=pos+np.array(best[4]); R.append((b,*pos)); print("     expected place %.1f / %.1f"%tuple(pos))
pickle.dump(R,open(S+"/search/own/fin_path.pkl","wb"))
