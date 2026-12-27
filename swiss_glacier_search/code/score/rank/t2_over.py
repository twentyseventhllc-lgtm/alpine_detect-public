import sys; sys.path[:0]=["/data/glacier_work/search/score/rank","/data/glacier_work/search/score/paint"]
from bread import *; import json,pandas as pd,cv2; K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
from pb import ovpage
q=pd.read_csv(S+"/search/score/rank/list1.csv").drop_duplicates("flight").sample(4,random_state=3)
for r in q.itertuples():
    u=K[r.flight]["nrgb"]; t,p,m,res,X,Y,nd=fastread.page(u); print(r.flight,"res",res,[ (int(z.subfiletype),z.shape,z.compression.name if hasattr(z.compression,'name') else z.compression) for z in t.pages][:14])
    P,X1,Y1,r1=ovpage(u,1); c0=int((r.Eb-10-X1)/r1); r0=int((Y1-r.Nb-10)/r1); a=fastread.window(u,P,r0,c0,100,100,4).astype(float); E0=X1+c0*r1; N1=Y1-r0*r1; f=int(round(r1/res)); cc=int(round((E0-X)/res)); rr=int(round((Y-N1)/res)); b=fastread.window(u,p,rr,cc,100*f,100*f,4).astype(float); mean=b.reshape(100,f,100,f,4).mean((1,3)); near=b[::f,::f]; g=cv2.resize(b.astype(np.float32),(100,100),interpolation=cv2.INTER_CUBIC)
    print("   level 1 res",r1,"factor",f,"offset",(E0-X)/res-cc,"| mean abs diff to 2x2 mean",np.abs(a-mean).mean().round(1),"to first pixel",np.abs(a-near).mean().round(1),"cubic",np.abs(a-g).mean().round(1),"| spread",a.std().round(1), "corner mean",np.abs(a-b[1::f,1::f]).mean().round(1))
