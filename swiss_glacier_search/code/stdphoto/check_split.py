"""check_split.py: are test and training places apart? For every band, hard place and people window used in training: the side of its ground, and the distance to the nearest test cell / test window / marked test person"""
import sys,glob; O="/data/glacier_work/search/stdphoto"; sys.path.insert(0,O); import numpy as np,pandas as pd; from split25 import side
I=pd.read_csv(O+"/bands/index.csv"); sk=pd.read_csv(O+"/bands/skip.csv"); I=I[~I.set_index(["file","pos"]).index.isin(sk.set_index(["file","pos"]).index)]; e0=[c for c in I.columns if c.lower() in("e0",)][0]; n1=[c for c in I.columns if c.lower() in("n1",)][0]
Q=[]
for r in I.itertuples():
    E,N=getattr(r,e0),getattr(r,n1); Q+=[(E+x,N-y) for x in range(25,1000,50) for y in (5,46)]
Q=np.array(Q); s=[side(int(a)//200*200,int(b)//200*200) for a,b in Q]; print("bands used",len(I),"points",len(Q),"sides",pd.Series(s).value_counts().to_dict())
T=pd.read_csv(O+"/list_test.csv"); W=pd.read_csv(O+"/win.csv"); P=pd.read_csv(O+"/people/test_people.csv")
def d(A,box):
    """smallest distance from points A to boxes (E0,N0,E1,N1)"""
    m=np.full(len(A),1e9)
    for a,b,c,e in box: m=np.minimum(m,np.hypot(np.maximum(np.maximum(a-A[:,0],A[:,0]-c),0),np.maximum(np.maximum(b-A[:,1],A[:,1]-e),0)))
    return m
tb=[(a,b,a+200,b+200) for a,b in zip(T.E,T.N)]; we=[c for c in W.columns if c=="E0"][0]; wb=[(a,b-64,a+64,b) for a,b in zip(W.E0,W.N1)]; pb=[(a,b,a,b) for a,b in zip(P.E,P.N)]
for n,b in (("test cells",tb),("test windows",wb),("test people",pb)): m=d(Q,b); print("bands to",n,"nearest m:",np.round(np.sort(m)[:3]),"share within 200 m",round(float((m<200).mean()),4))
f=sorted(glob.glob(O+"/hard25/places_*.csv"))
if f:
    H=pd.concat([pd.read_csv(x) for x in f]); h=H[["E","N"]].values; print("hard places",len(H),"sides",pd.Series([side(int(a)//200*200,int(b)//200*200) for a,b in h]).value_counts().to_dict())
    for n,b in (("test cells",tb),("test windows",wb),("test people",pb)): m=d(h,b); print("  to",n,np.round(np.sort(m)[:3]))
p=pd.read_csv(O+"/people/train.csv"); print("training people",len(p),"sides",pd.Series([side(int(a)//200*200,int(b)//200*200) for a,b in zip(p.E,p.N)]).value_counts().to_dict(),"nearest test cell",np.round(np.sort(d(p[["E","N"]].values,tb))[:2]))
print("test sides: cells",pd.Series([side(a,b) for a,b in zip(T.E,T.N)]).value_counts().to_dict(),"windows",pd.Series([side(int(a+32)//200*200,int(b-32)//200*200) for a,b in zip(W.E0,W.N1)]).value_counts().to_dict(),"people",pd.Series([side(int(a)//200*200,int(b)//200*200) for a,b in zip(P.E,P.N)]).value_counts().to_dict())
