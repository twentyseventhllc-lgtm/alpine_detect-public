"""people_cut.py: real people on the 25 cm photos of the Jungfraujoch (training block), marked by eye on numbered crops (people/picks.json) -> people/train/ID.png (64 m windows, 10 cm pixels) and people/train.csv (window,year,E0,N1,E,N,x,y) for the training"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,json; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import cv2,cache,fastread,pandas as pd; from split25 import side; cache.use(O+"/store_people.db"); fastread.pool(3); D0=pd.read_csv(O+"/people/cand.csv"); R=[]; os.makedirs(O+"/people/train",exist_ok=True)
for key,ids in json.load(open(O+"/people/picks.json")).items():
    area,y=key.rsplit("_",1); y=int(y); D=D0[(D0.area==area)&(D0.year==y)].reset_index(drop=True).loc[ids]; P=[]
    for r in D.sort_values("size",ascending=False).itertuples():
        if all((r.E-a)**2+(r.N-b)**2>.9**2 for a,b in P): P.append((r.E,r.N))
    assert all(side(int(a)//200*200,int(b)//200*200)=="train" for a,b in P); left=list(P); k=0
    while left:
        a,b=left[0]; E0,N1=np.floor(a-32),np.floor(b+32); img,v,_=read(E0,N1-64,E0+64,N1,0,y,3); w=f"{key}_{k:03d}"; k+=1; cv2.imwrite(f"{O}/people/train/{w}.png",img[...,::-1]); q=[p for p in P if E0+1<p[0]<E0+63 and N1-63<p[1]<N1-1]; R+=[(w,y,E0,N1,p[0],p[1],round((p[0]-E0)*10,1),round((N1-p[1])*10,1)) for p in q]; left=[p for p in left if not(E0+8<p[0]<E0+56 and N1-56<p[1]<N1-8)]
    print(key,len(ids),"marks",len(P),"people",k,"windows")
pd.DataFrame(R,columns="window,year,E0,N1,E,N,x,y".split(",")).to_csv(O+"/people/train.csv",index=False); print(len(R))
