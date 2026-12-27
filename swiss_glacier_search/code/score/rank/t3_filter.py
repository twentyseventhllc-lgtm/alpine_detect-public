import sys; sys.path[:0]=["/data/glacier_work/search/score/rank","/data/glacier_work/search/score/paint"]
from bread import *; import json,pandas as pd,cv2; K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
from pb import ovpage
q=pd.read_csv(S+"/search/score/rank/list1.csv").drop_duplicates("flight").sample(3,random_state=5)
def F(b,w=(1,3,3,1)):
    """half size like the files' own coarser level"""
    k=np.array(w,float); k/=k.sum(); n=len(k)//2-1; h,wd=b.shape[0]//2,b.shape[1]//2; p=np.pad(b.astype(float),((n,n),(n,n),(0,0)),mode="edge"); y=sum(k[i]*p[i:i+2*h:2] for i in range(len(k))); return sum(k[i]*y[:,i:i+2*wd:2] for i in range(len(k)))
for r in q.itertuples():
    u=K[r.flight]["nrgb"]; t,p,m,res,X,Y,nd=fastread.page(u); P,X1,Y1,r1=ovpage(u,1); c0=int((r.Eb-10-X1)/r1); r0=int((Y1-r.Nb-10)/r1); a=fastread.window(u,P,r0,c0,100,100,4).astype(float); b=fastread.window(u,p,2*r0-8,2*c0-8,216,216,4).astype(float); 
    for w in ((1,1),(1,3,3,1),(1,2,2,1),(-1,9,9,-1),(1,7,7,1)): f=F(b,w)[4:104,4:104]; d=np.abs(a-f); print(r.flight,w,"mean",d.mean().round(2),"max",d.max().round(1))
