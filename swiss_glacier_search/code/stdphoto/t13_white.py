import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import cache,fastread,pandas as pd,cv2; cv2.setNumThreads(1); cache.use(O+"/store_test.db"); fastread.pool(2); h=pd.read_csv(O+"/fetched_test.csv"); R=[]
for r in h.itertuples():
    a,v,_=read(r.E-6,r.N-6,r.E+206,r.N+206,1,int(r.year),2); w=a.min(2)==255; b=a.max(2)==0; o=cv2.morphologyEx(w.astype(np.uint8),cv2.MORPH_OPEN,np.ones((31,31),np.uint8)); R.append((r.E,r.N,r.year,w.mean(),o.mean(),b.mean(),(~v).mean(),(a.max(2)<=4).mean()))
D=pd.DataFrame(R,columns="E,N,year,white,white_open,black0,invalid,black4".split(",")); print(len(D),D[["white","white_open","black0","invalid","black4"]].describe().round(4).to_string()); print(D[(D.white_open>0)|(D.invalid>0)].to_string())
