"""pv.py OUT.jpg E0 N0 E1 N1 YEAR level scale : cut of the photo with a grid in metres (for looking)"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import cv2,cache,fastread; cache.use(O+"/store_people.db"); fastread.pool(3)
o,E0,N0,E1,N1,y,l,sc=sys.argv[1],*map(float,sys.argv[2:6]),int(sys.argv[6]),int(sys.argv[7]),float(sys.argv[8]); a,v,Y=read(E0,N0,E1,N1,l,y,3); r=.1*2**l; b=cv2.resize(a,None,fx=sc,fy=sc,interpolation=cv2.INTER_CUBIC if sc>1 else cv2.INTER_AREA)[...,::-1].copy(); st=float(sys.argv[9]) if len(sys.argv)>9 else 100.
lo,hi=np.percentile(b,[1,99.8]); b=np.clip((b.astype(np.float32)-lo)/(hi-lo)*255,0,255).astype(np.uint8)
for x in np.arange(np.ceil(E0/st)*st,E1,st): p=int((x-E0)/r*sc); cv2.line(b,(p,0),(p,8),(0,0,255),1); cv2.putText(b,f"{x-E0:.0f}",(p+2,12),0,.4,(0,0,255),1)
for x in np.arange(np.ceil(N0/st)*st,N1,st): p=int((N1-x)/r*sc); cv2.line(b,(0,p),(8,p),(0,0,255),1); cv2.putText(b,f"{x-N0:.0f}",(10,p+4),0,.4,(0,0,255),1)
cv2.imwrite(o,b,[1,85]); print(Y,b.shape)
