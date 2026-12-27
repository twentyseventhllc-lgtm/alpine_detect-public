"""nopicview.py LIST.csv OUT_PREFIX [FROM]: pictures for review things that never got a crop (4 m natural | 4 m strong | 16 m), read from the original tiles; label = row number"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,fastread; from concurrent.futures import ThreadPoolExecutor
T=pd.read_csv(S+"/search/stdphoto/tiles.csv"); L=pd.read_csv(sys.argv[1]); fr=int(sys.argv[3]) if len(sys.argv)>3 else 0; L=L.iloc[fr:]; Z=200
def get(E,N,h,y):
    W=int(round(2*h/.1)); A=np.zeros((W,W,3),np.uint8)
    for tE in range(int((E-h)//1000),int((E+h-.01)//1000)+1):
        for tN in range(int((N-h)//1000),int((N+h-.01)//1000)+1):
            q=T[(T.tE==tE)&(T.tN==tN)&(T.year==y)]
            if not len(q): continue
            e0,n0,e1,n1=max(E-h,tE*1000),max(N-h,tN*1000),min(E+h,tE*1000+1000),min(N+h,tN*1000+1000)
            if e1-e0<.3 or n1-n0<.3: continue
            d=fastread.read(q.href.iloc[0],e0,n0,e1,n1,conns=2); x=d["img"][...,:3]; i,j=int(round((N+h-d["N1"])/.1)),int(round((d["E0"]-(E-h))/.1)); hh,w=x.shape[:2]; i2,j2=max(i,0),max(j,0); x=x[i2-i:min(hh,W-i),j2-j:min(w,W-j)]; A[i2:i2+x.shape[0],j2:j2+x.shape[1]]=x
    return A
def one(t):
    k,r=t; y=int(str(r.photo).split("+")[0])
    try: f=get(r.E,r.N,8,y).astype(np.float32)
    except Exception as e: print(k,"failed",str(e)[:60]); return np.zeros((16+Z,3*Z+4,3),np.uint8)
    w=f.reshape(-1,3); w=w[w.max(1)>6]
    if len(w)<50: print(k,"empty"); w=np.ones((60,3))*100
    md=np.maximum(np.median(w,0),1); l=md.mean(); n=f/l*118*.35+f/md*118*.65; g=n.mean(2,keepdims=True); s=g+(n-g)*2.4; c=f.shape[0]//2; m=20
    u=lambda q:cv2.resize(np.clip(q,0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_CUBIC); p=np.hstack([u(n[c-m:c+m,c-m:c+m]),u(s[c-m:c+m,c-m:c+m]),u(n)]); p[:,[Z-1,2*Z-1]]=0
    b=np.full((16,3*Z,3),235,np.uint8); cv2.putText(b,str(k),(3,12),0,.45,(0,0,0),1,cv2.LINE_AA); return cv2.copyMakeBorder(np.vstack([b,p]),0,0,0,4,cv2.BORDER_CONSTANT)
with ThreadPoolExecutor(6) as ex: R=list(ex.map(one,[(k,r) for k,r in zip(L.index,L.itertuples())]))
for a in range(0,len(R),24):
    t=R[a:a+24]; t+=[np.zeros_like(R[0])]*((-len(t))%4); cv2.imwrite(f"{sys.argv[2]}{a//24}.jpg",np.vstack([np.hstack(t[j:j+4]) for j in range(0,len(t),4)])[...,::-1],[1,90])
print(len(R),"places",(len(R)+23)//24,"pictures")
