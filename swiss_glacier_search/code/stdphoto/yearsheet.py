"""yearsheet.py OUT.jpg E N [half=6]: the same place on every countrywide photo of the catalogue (newest first), 12 m wide"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import cv2,cache,fastread; cache.use(O+"/store_people.db"); fastread.pool(3); out=sys.argv[1]; H=6.; P=[tuple(map(float,q.split(","))) for q in sys.argv[2:]]; R=[]
for E,N in P:
    C=[]
    for y,_ in tiles()[(int(E)//1000,int(N)//1000)]:
        e,n=np.floor(E*10)/10,np.floor(N*10)/10; a,v,_=read(e-H,n-H,e+H,n+H,0,y,3); lo,hi=np.percentile(a,[.3,99.7]); a=np.clip((a.astype(np.float32)-lo)/max(hi-lo,60)*255,0,255).astype(np.uint8); q=cv2.resize(a,(420,420),interpolation=cv2.INTER_CUBIC)[...,::-1].copy(); cv2.putText(q,f"{E:.0f} {N:.0f}  {y}",(4,16),0,.5,(0,0,0),3); cv2.putText(q,f"{E:.0f} {N:.0f}  {y}",(4,16),0,.5,(0,255,255),1); C.append(cv2.copyMakeBorder(q,1,1,1,1,cv2.BORDER_CONSTANT))
    while len(C)<4: C.append(np.zeros_like(C[0]))
    R.append(np.hstack(C[:4]))
cv2.imwrite(out,np.vstack(R),[1,90])
