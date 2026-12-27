"""near_sheet.py OUT.jpg AREA dist cmax max YEAR [YEAR..]: like cand_sheet, only dots within dist m of people seen on the glacier flights (busy routes)"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import cv2,cache,fastread,pandas as pd; cache.use(O+"/store_people.db"); fastread.pool(3); D0=pd.read_csv(O+"/people/cand.csv"); Q=pd.read_csv(S+"/search/net/data/people_plain.csv"); Q=Q[Q.kind=="person"][["E","N"]].values; out,area,dist,cm,mx=sys.argv[1],sys.argv[2],float(sys.argv[3]),float(sys.argv[4]),int(sys.argv[5]); C=[]; L=[]
for y in map(int,sys.argv[6:]):
    D=D0[(D0.area==area)&(D0.year==y)].reset_index(drop=True); d=np.array([np.hypot(Q[:,0]-a,Q[:,1]-b).min() for a,b in zip(D.E,D.N)]); D=D[(d<dist)&(D.contrast<cm)&(D["size"]<=45)]; print(area,y,len(D)); D=D.sort_values("contrast"); keep=[]
    for r in D.itertuples():
        if all((r.E-q.E)**2+(r.N-q.N)**2>2.2**2 for q in keep): keep.append(r)
        if len(keep)>=mx: break
    for r in sorted(keep,key=lambda r:(round(r.N/40),r.E)):
        e,n=np.floor(r.E*10)/10,np.floor(r.N*10)/10; a,v,_=read(e-6,n-6,e+6,n+6,0,y,3); lo,hi=np.percentile(a,[.2,99.8]); a=np.clip((a.astype(np.float32)-lo)/max(hi-lo,50)*255,0,255).astype(np.uint8); q=cv2.resize(a,(150,150),interpolation=cv2.INTER_CUBIC)[...,::-1].copy(); t=f"{len(L)} {y%100}"; cv2.putText(q,t,(3,13),0,.42,(0,0,0),3); cv2.putText(q,t,(3,13),0,.42,(0,255,255),1); C.append(cv2.copyMakeBorder(q,1,1,1,1,cv2.BORDER_CONSTANT)); L.append(f"{area}_{y}:{r.Index}")
n=12; open(out.replace(".jpg",".txt"),"w").write("\n".join(L))
while len(C)%n: C.append(np.zeros_like(C[0]))
cv2.imwrite(out,np.vstack([np.hstack(C[i:i+n]) for i in range(0,len(C),n)]),[1,85])
