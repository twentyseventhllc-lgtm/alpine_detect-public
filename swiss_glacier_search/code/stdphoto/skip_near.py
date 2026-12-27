"""skip_near.py: adds to bands/skip.csv every training band that touches ground of another side than 'train' or comes nearer than 200 m to a test cell or a test window"""
import sys; O="/data/glacier_work/search/stdphoto"; sys.path.insert(0,O); import numpy as np,pandas as pd; from split25 import side
def d(A,box):
    m=np.full(len(A),1e9)
    for a,b,c,e in box: m=np.minimum(m,np.hypot(np.maximum(np.maximum(a-A[:,0],A[:,0]-c),0),np.maximum(np.maximum(b-A[:,1],A[:,1]-e),0)))
    return m
I=pd.read_csv(O+"/bands/index.csv"); sk=pd.read_csv(O+"/bands/skip.csv"); have=set(zip(sk.file,sk.pos)); T=pd.read_csv(O+"/list_test.csv"); W=pd.read_csv(O+"/win.csv"); tb=[(a,b,a+200,b+200) for a,b in zip(T.E,T.N)]+[(a,b-64,a+64,b) for a,b in zip(W.E0,W.N1)]; new=[]
for r in I.itertuples():
    if (r.file,r.pos) in have: continue
    P=np.array([(r.E0+x,r.N1-y) for x in range(5,1000,10) for y in (1,25,50)]); s={side(int(a)//200*200,int(b)//200*200) for a,b in P}
    if s!={"train"} or d(P,tb).min()<200: new.append((r.file,r.pos))
print(len(have),"bands left out before,",len(new),"more now"); q=pd.concat([sk,pd.DataFrame(new,columns=["file","pos"])]); q.to_csv(O+"/bands/skip.csv",index=False)
