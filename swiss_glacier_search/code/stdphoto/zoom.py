"""zoom.py OUT.jpg YEAR E0 N1 x0,y0,x1,y1 [x0,y0,x1,y1 ...] scale : cuts (pixels of 10 cm from the corner E0,N1) with pixel numbers at the rim"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import cv2,cache,fastread; cache.use(O+"/store_people.db"); fastread.pool(3); out,y,E0,N1=sys.argv[1],int(sys.argv[2]),float(sys.argv[3]),float(sys.argv[4]); sc=float(sys.argv[-1]); P=[]
for q in sys.argv[5:-1]:
    x0,y0,x1,y1=map(int,q.split(",")); a,v,_=read(E0+x0*.1,N1-y1*.1,E0+x1*.1,N1-y0*.1,0,y,3); lo,hi=np.percentile(a,[.3,99.8]); a=np.clip((a.astype(np.float32)-lo)/max(hi-lo,50)*255,0,255).astype(np.uint8); b=cv2.resize(a,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC)[...,::-1].copy()
    for x in range((x0+19)//20*20,x1,20): p=int((x-x0)*sc); cv2.line(b,(p,0),(p,6),(0,0,255),1); cv2.putText(b,str(x),(p+2,11),0,.36,(0,0,255),1)
    for z in range((y0+19)//20*20,y1,20): p=int((z-y0)*sc); cv2.line(b,(0,p),(6,p),(0,0,255),1); cv2.putText(b,str(z),(8,p+4),0,.36,(0,0,255),1)
    P.append(b)
w=max(p.shape[1] for p in P); cv2.imwrite(out,np.vstack([cv2.copyMakeBorder(p,0,4,0,w-p.shape[1],cv2.BORDER_CONSTANT) for p in P]),[1,88])
