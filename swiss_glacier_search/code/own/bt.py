import os; os.environ.update(OMP_NUM_THREADS="1")
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,cv2,fastread,pickle; from nirsweep3 import K; from motion import track
E,N=2654881.6,1155026.8; res=.2; H=110; a,b="kry-2025-09-18t11020000","kry-2024-08-22t08420000"; Q=[fastread.read(K[k]["rgb"],E-H,N-H,E+H,N+H,conns=5) for k in (a,b)]; pickle.dump(Q,open(S+"/search/own/bt.pkl","wb"))
def gr(d):
    g=d["img"][...,:3].astype(np.float32).mean(2); g=cv2.GaussianBlur(g,(0,0),.9); k=d["res"]/res; w=int(2*H/res); M=np.float32([[k,0,(d["E0"]-(E-H))/res+.5*k-.5],[0,k,((N+H)-d["N1"])/res+.5*k-.5]]); return cv2.warpAffine(g,M,(w,w)),cv2.warpAffine(d["valid"].astype(np.uint8),M,(w,w),flags=0)>0
A,B=gr(Q[0]),gr(Q[1]); print("valid",A[1].mean(),B[1].mean())
P=[(E+i,N+j) for i in range(-50,51,20) for j in range(-50,51,20)]
for patch in (20,30,44):
    t=track(A[0],B[0],E-H,N+H,P,res=res,patch=patch,reach=36,s=2.5); print("patch",patch,len(t)); print(t.sort_values("gap",ascending=False).head(12).round(2).to_string())
im=[]
for g,_ in (A,B): c=int(H/res); w=int(60/res); x=g[c-w:c+w,c-w:c+w]; im.append(np.clip((x/np.median(x)-.3)/1.5,0,1)**.8*255)
cv2.imwrite("own/bt.jpg",np.hstack(im).astype(np.uint8))
