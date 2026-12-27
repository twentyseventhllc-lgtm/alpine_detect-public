"""topsheet.py OUT.jpg out/c_TAG_MODE.csv N [skip=0] [cols=10] [half=60] [lo=] [hi=]: crops (12 m, left; 5 m larger view is the same picture) of the strongest places on the test cells, strongest first; number, year, E, N in OUT.txt"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; O="/data/glacier_work/search/stdphoto"; sys.path.insert(0,O); from std import *; import cv2,cache,fastread,pandas as pd; cache.use(O+"/store_test.db"); fastread.pool(3); out,f,n=sys.argv[1],sys.argv[2],int(sys.argv[3]); opt=dict(a.split("=") for a in sys.argv[4:]); A=pd.read_csv(O+"/"+f); A=A[(A.z<float(opt.get("hi",99)))&(A.z>=float(opt.get("lo",-99)))].sort_values("z",ascending=False).iloc[int(opt.get("skip",0)):][:n]; H=int(opt.get("half",60))*.1; C=[]; L=[]
for k,r in enumerate(A.itertuples()):
    e,no=np.floor(r.x*10)/10,np.floor(r.y*10)/10; a,v,_=read(e-H,no-H,e+H,no+H,0,int(r.year),3); lo,hi=np.percentile(a,[.5,99.7]); a=np.clip((a.astype(np.float32)-lo)/max(hi-lo,45)*255,0,255).astype(np.uint8); q=cv2.resize(a,(180,180),interpolation=cv2.INTER_CUBIC)[...,::-1].copy(); t=f"{k} {r.z:.1f} {int(r.year)%100}"; cv2.putText(q,t,(3,13),0,.45,(0,0,0),3); cv2.putText(q,t,(3,13),0,.45,(0,255,255),1); C.append(cv2.copyMakeBorder(q,1,1,1,1,cv2.BORDER_CONSTANT)); L.append(f"{k},{r.x},{r.y},{int(r.year)},{r.z}")
c=int(opt.get("cols",10)); open(O+"/"+out.replace(".jpg",".txt"),"w").write("\n".join(L))
while len(C)%c: C.append(np.zeros_like(C[0]))
cv2.imwrite(O+"/"+out,np.vstack([np.hstack(C[i:i+c]) for i in range(0,len(C),c)]),[1,86])
