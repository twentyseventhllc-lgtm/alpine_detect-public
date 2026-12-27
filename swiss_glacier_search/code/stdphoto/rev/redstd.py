"""redstd.py E0 N0 E1 N1 YEAR OUT.jpg [hue=red|blue|any] [min=.10] [top=60] [lit=70]: all strongly coloured small things of a window in the countrywide photo of a year (20 cm pixels, ONE AT A TIME because of the memory): list + map with numbers. lit = least brightness of the ground (0-255), so that noise in deep shade is left out"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,fastread
o=dict(a.split("=",1) for a in sys.argv[1:] if "=" in a); a_=[a for a in sys.argv[1:] if "=" not in a]; E0,N0,E1,N1=[round(float(v)) for v in a_[:4]]; y=int(a_[4]); out=a_[5]; H=o.get("hue","red"); mn=float(o.get("min",.10)); top=int(o.get("top",60)); lit=float(o.get("lit",70)); T=pd.read_csv(S+"/search/stdphoto/tiles.csv"); r=.2; W,Hh=int(round((E1-E0)/r)),int(round((N1-N0)/r)); A=np.zeros((Hh,W,3),np.uint8)
for tE in range(E0//1000,(E1-1)//1000+1):
    for tN in range(N0//1000,(N1-1)//1000+1):
        q=T[(T.tE==tE)&(T.tN==tN)&(T.year==y)]
        if not len(q): print("no photo",tE,tN,y,"years",sorted(T[(T.tE==tE)&(T.tN==tN)].year)); continue
        e0,n0,e1,n1=max(E0,tE*1000),max(N0,tN*1000),min(E1,tE*1000+1000),min(N1,tN*1000+1000)
        for n in range(n0,n1,200):                       # strips of 200 m
            m=min(n+200,n1); d=fastread.read(q.href.iloc[0],e0,n,e1,m,conns=6); x=d["img"][...,:3]; a,b=int(round((m-d["N1"])*10)),int(round((d["E0"]-e0)*10)); B=np.zeros(((m-n)*10,(e1-e0)*10,3),np.uint8); h,w=x.shape[:2]; a2,b2=max(a,0),max(b,0); x=x[a2-a:min(h,B.shape[0]-a),b2-b:min(w,B.shape[1]-b)]; B[a2:a2+x.shape[0],b2:b2+x.shape[1]]=x; B=cv2.resize(B,None,fx=.5,fy=.5,interpolation=cv2.INTER_AREA); i,j=int(round((N1-m)/r)),int(round((e0-E0)/r)); A[i:i+B.shape[0],j:j+B.shape[1]]=B
s=cv2.resize(A,None,fx=.1,fy=.1,interpolation=cv2.INTER_AREA); loc=cv2.resize(cv2.medianBlur(s,5),(W,Hh),interpolation=cv2.INTER_LINEAR).astype(np.float32); f=cv2.GaussianBlur(A,(0,0),.8).astype(np.float32); dark=(f.max(2)<30)|(loc.max(2)<lit); f/=np.maximum(loc,12); l=np.maximum(f.mean(2),.25); f/=l[...,None]
z=(f[...,0]-np.maximum(f[...,1],f[...,2])) if H=="red" else (f[...,2]-np.maximum(f[...,0],f[...,1])) if H=="blue" else f.max(2)-f.min(2); z[dark|(l<.3)]=0; del loc,f; w0=z.copy(); L=[]
for i in range(top):
    _,mx,_,p=cv2.minMaxLoc(w0)
    if mx<mn: break
    cv2.circle(w0,p,5,-1,-1); m=(z[max(p[1]-6,0):p[1]+7,max(p[0]-6,0):p[0]+7]>mx*.5); L.append((i,round(E0+(p[0]+.5)*r,1),round(N1-(p[1]+.5)*r,1),round(float(mx),2),round(float(m.sum())*.04,2),A[p[1],p[0]].tolist()))
print(y,len(L),"things, noise",round(float(np.std(z[z!=0])),3)); [print(*q) for q in L]
k=min(1.,1500/max(W,Hh)); n=np.clip(cv2.resize(A,None,fx=k,fy=k,interpolation=cv2.INTER_AREA).astype(np.float32)*min(2.,130/max(A[::9,::9][A[::9,::9].max(2)>0].mean(),1)),0,255).astype(np.uint8).copy()
for q in L: p=(int((q[1]-E0)/r*k),int((N1-q[2])/r*k)); cv2.circle(n,p,9,(255,0,255),1,cv2.LINE_AA); cv2.putText(n,str(q[0]),(p[0]+9,p[1]-5),0,.4,(255,255,0),1,cv2.LINE_AA)
b=int(50/r*k); cv2.line(n,(n.shape[1]-10-b,n.shape[0]-10),(n.shape[1]-10,n.shape[0]-10),(255,0,255),2); cv2.imwrite(out,n[...,::-1],[1,90])
