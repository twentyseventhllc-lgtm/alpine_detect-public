"""t2_paint.py PART NPARTS SECONDS: softscan on the painted windows (4 things each) and on the unpainted window -> t2_PART.pkl"""
import sys,time; S="/data/glacier_work"; sys.path[:0]=[S+"/search/soft",S+"/search",S+"/search/score/paint"]; sys.dont_write_bytecode=True
from softscan import *; from load_painted import get
P=pd.read_csv(S+"/search/score/paint/painted.csv"); P=P[~P.surface.isin(["water","unclear"])]; I=np.random.default_rng(5).permutation(sorted(P.id.unique())); part,np_,lim=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]); t0=time.time(); A=[]; n=0; p5=dict(zip(P.id,P.p5))
for i in I[part::np_]:
    if time.time()-t0>lim: break
    n+=1
    for v in (-1,0,1,2,3):
        d=get(i,max(v,0)); img=d["orig"] if v<0 else d["img"]; E,N=d["E"],d["N"]; T=softscan(dict(img=img,valid=d["valid"],res=d["res"],E0=d["E0"],N1=d["N1"]),E-7,N-7,E+7,N+7,"x"); T["low5"]=T.nirabs<=p5[i]
        if v>=0 and len(T): foot=cv2.dilate((d["cov"]>.2).astype(np.uint8),np.ones((5,5),np.uint8))>0; a=((T.E-d["E0"])/d["res"]-.5).round().astype(int).clip(0,foot.shape[1]-1); b=((d["N1"]-T.N)/d["res"]-.5).round().astype(int).clip(0,foot.shape[0]-1); T["hit"]=foot[b,a]
        else: T["hit"]=False
        T["id"]=i; T["v"]=v; A.append(T)
pd.concat(A).to_pickle(S+f"/search/soft/t2_{part}.pkl"); pd.Series(I[part::np_][:n]).to_csv(S+f"/search/soft/t2_{part}.ids",index=False,header=False); print(part,n,"windows",round(time.time()-t0),"s")
