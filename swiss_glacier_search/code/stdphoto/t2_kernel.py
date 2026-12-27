import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import cv2,time
fastread.pool(8); L=lambda x:x.astype(np.float64)@np.array([.299,.587,.114])
for tE,tN,y in ((2656,1128,2023),(2718,1190,2025),(2651,1160,2024)):
    a,v,_=read(tE*1000+300,tN*1000+300,tE*1000+505,tN*1000+505,0,y); b,_,_=read(tE*1000+300,tN*1000+300,tE*1000+505,tN*1000+505,1,y); A,B=L(a),L(b); H=B.shape[0]; F=[]; ij=[(i,j) for i in range(-3,5) for j in range(-3,5)]
    for i,j in ij: F.append(np.roll(A,(-i,-j),(0,1))[::2,::2][4:-4,4:-4].ravel())
    F=np.stack(F,1); t=B[4:-4,4:-4].ravel(); w,res,_,_=np.linalg.lstsq(F,t,rcond=None); K=w.reshape(8,8); print(y,"rms left",np.sqrt(((F@w-t)**2).mean()).round(2),"sum",w.sum().round(3)); print(K.round(3)); print("rows",K.sum(1).round(3))
    for n,q in (("cubic area",cv2.resize(A,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA)),): print(n,np.sqrt(((q-B)**2).mean()).round(2))
# border tiles: value outside
T=tiles(); 
for tE,tN in ((2629,1087),(2621,1090),(2624,1088),(2552,1109),(2800,1137)):
    if (tE,tN) in T: a,v,_=read(tE*1000,tN*1000,tE*1000+1000,tN*1000+1000,1); print(tE,tN,T[(tE,tN)][0][0],"black",(a.max(2)==0).mean().round(3),"white",(a.min(2)==255).mean().round(3),"valid",v.mean().round(3))
