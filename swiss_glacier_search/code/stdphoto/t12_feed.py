"""look at training windows: python t12_feed.py OUT.jpg n seed [other=]"""
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from feed25 import *
rng=np.random.default_rng(int(sys.argv[3])); lib=Lib(); hard=float(sys.argv[5]) if len(sys.argv)>5 else 0.; G=Ground25(rng,hard,float(sys.argv[6]) if len(sys.argv)>6 else .08,float(sys.argv[7]) if len(sys.argv)>7 else 0.); P=[]; t0=time.time(); n=int(sys.argv[2]); T=[]; V=[]
for i in range(n):
    x,m,y,info,src,h=one(G,lib,rng,other=float(sys.argv[4])); V+=[i_[2] for i_ in info]
    if i<20:
        q=x[...,::-1].copy(); lb=cv2.resize(y,(256,256),interpolation=cv2.INTER_NEAREST); f=cv2.resize(q,(512,512),interpolation=cv2.INTER_CUBIC); k=cv2.resize(((lb>0)&(lb<255)).astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST); c,_=cv2.findContours(cv2.dilate(k,np.ones((9,9),np.uint8)),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE); cv2.drawContours(f,c,-1,(0,255,255),1); k=cv2.resize((lb==255).astype(np.uint8),(512,512),interpolation=cv2.INTER_NEAREST); cv2.putText(f,f"src{src} {len(info)}",(5,15),0,.5,(0,0,255),1); P.append(cv2.copyMakeBorder(f,2,2,2,2,cv2.BORDER_CONSTANT))
print(n,"windows",round((time.time()-t0)/n*1000),"ms each; visible share",np.mean(np.array(V)>VIS).round(2)); cv2.imwrite(sys.argv[1],np.vstack([np.hstack(P[i:i+4]) for i in range(0,len(P)//4*4,4)]),[1,85])
