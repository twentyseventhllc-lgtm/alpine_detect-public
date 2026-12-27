"""win.py OUT.jpg PX "E,N,HALF,YEAR" ... : plain windows of the countrywide photos (any size up to 60 m half), natural and strong colours side by side, metre grid ticks at the edge"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,fastread; T=pd.read_csv(S+"/search/stdphoto/tiles.csv"); Z=int(sys.argv[2]); R=[]
for a in sys.argv[3:]:
    E,N,h,y=a.split(",")[:4]; E,N,h,y=float(E),float(N),float(h),int(y); W=int(round(2*h/.1)); A=np.zeros((W,W,3),np.uint8)
    for tE in range(int((E-h)//1000),int((E+h-.01)//1000)+1):
        for tN in range(int((N-h)//1000),int((N+h-.01)//1000)+1):
            q=T[(T.tE==tE)&(T.tN==tN)&(T.year==y)]
            if not len(q): continue
            e0,n0,e1,n1=max(E-h,tE*1000),max(N-h,tN*1000),min(E+h,tE*1000+1000),min(N+h,tN*1000+1000)
            if e1-e0<.5 or n1-n0<.5: continue
            d=fastread.read(q.href.iloc[0],e0,n0,e1,n1,conns=6); x=d["img"][...,:3]; i,j=int(round((N+h-d["N1"])/.1)),int(round((d["E0"]-(E-h))/.1)); hh,w=x.shape[:2]; i2,j2=max(i,0),max(j,0); x=x[i2-i:min(hh,W-i),j2-j:min(w,W-j)]; A[i2:i2+x.shape[0],j2:j2+x.shape[1]]=x
    f=A.astype(np.float32); w=f.reshape(-1,3); w=w[w.max(1)>4]; md=np.maximum(np.median(w,0),1) if len(w) else np.ones(3)*100; l=md.mean(); n=f/l*118*.35+f/md*118*.65; g=n.mean(2,keepdims=True); s=g+(n-g)*2.4; t=[]
    for z in (n,s):
        z=cv2.resize(np.clip(z,0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_CUBIC if W<Z else cv2.INTER_AREA)
        for k in range(0,int(2*h)+1,5 if h<=30 else 20): p=int(k/(2*h)*Z); cv2.line(z,(p,0),(p,7),(255,0,255),1); cv2.line(z,(0,p),(7,p),(255,0,255),1)
        t.append(cv2.copyMakeBorder(z,0,0,0,3,cv2.BORDER_CONSTANT))
    t=np.hstack(t); b=np.full((16,t.shape[1],3),235,np.uint8); cv2.putText(b,f"{E:.1f}/{N:.1f} {y}  {2*h:.0f} m",(3,12),0,.45,(0,0,0),1,cv2.LINE_AA); R.append(cv2.copyMakeBorder(np.vstack([b,t]),0,4,0,6,cv2.BORDER_CONSTANT))
R+=[np.zeros_like(R[0])]*(len(R)%2); cv2.imwrite(sys.argv[1],np.vstack([np.hstack(R[j:j+2]) for j in range(0,len(R),2)])[...,::-1],[1,91])
