"""bigstd.py OUT_PREFIX LIST.csv i,i,i [sizes=4,14,60] [px=270]: large view of things of the 25 cm search from the original tile: natural at 4 m, strong at 4 m, natural at 14 and 60 m; two places per row, 10 places per picture"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/search/stdphoto/rev"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,fastread; from concurrent.futures import ThreadPoolExecutor as TP
o=dict(a.split("=",1) for a in sys.argv[1:] if "=" in a); a_=[a for a in sys.argv[1:] if "=" not in a]; out,L=a_[0],pd.read_csv(a_[1]); I=[int(v) for v in a_[2].split(",") if v]; SZ=[float(v) for v in o.get("sizes","4,14,60").split(",")]; Z=int(o.get("px",270)); T=pd.read_csv(S+"/search/stdphoto/tiles.csv"); D={(r.tE,r.tN,int(r.year)):r.href for r in T.itertuples()}; Y={}
for r in T.itertuples(): Y.setdefault((r.tE,r.tN),[]).append(int(r.year))
def pic(E,N,h,y):
    W=int(round(2*h/.1)); A=np.zeros((W,W,3),np.uint8)
    for tE in range(int((E-h)//1000),int((E+h-.01)//1000)+1):
        for tN in range(int((N-h)//1000),int((N+h-.01)//1000)+1):
            u=D.get((tE,tN,y)) or (D.get((tE,tN,min(Y[(tE,tN)],key=lambda v:abs(v-y)))) if (tE,tN) in Y else None)
            if not u: continue
            e0,n0,e1,n1=max(E-h,tE*1000),max(N-h,tN*1000),min(E+h,tE*1000+1000),min(N+h,tN*1000+1000)
            if e1-e0<.5 or n1-n0<.5: continue
            d=fastread.read(u,e0,n0,e1,n1,conns=2); x=d["img"][...,:3]; a,b=int(round((N+h-d["N1"])/.1)),int(round((d["E0"]-(E-h))/.1)); hh,w=x.shape[:2]; a2,b2=max(a,0),max(b,0); x=x[a2-a:min(hh,W-a),b2-b:min(w,W-b)]; A[a2:a2+x.shape[0],b2:b2+x.shape[1]]=x
    return A
def one(i):
    r=L.iloc[i]; E,N=float(r.E),float(r.N); y=int(str(r.photo)[:4]); h=max(SZ)/2+.5; f=pic(E,N,h,y).astype(np.float32); c=f.shape[0]//2; t=[]
    for k,s in enumerate([SZ[0]]+SZ):
        q=f[c-int(s*5):c+int(s*5),c-int(s*5):c+int(s*5)]; q0=f[c-70:c+70,c-70:c+70] if s<=14 else q; w=q0.reshape(-1,3); w=w[w.max(1)>4]; md=np.maximum(np.median(w,0),1); l=md.mean(); z=q/l*118*.35+q/md*118*.65
        if k==1: g=z.mean(2,keepdims=True); z=g+(z-g)*2.4
        z=cv2.resize(np.clip(z,0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_CUBIC if s*10<Z else cv2.INTER_AREA); b=int(Z/s*(1 if s<30 else 10)); cv2.line(z,(Z-6-b,Z-6),(Z-6,Z-6),(255,0,255),2); t.append(cv2.copyMakeBorder(z,0,0,0,2,cv2.BORDER_CONSTANT))
    t=np.hstack(t); b=np.full((16,t.shape[1],3),235,np.uint8); cv2.putText(b,f"{i}  {E:.1f}/{N:.1f}  {y}",(3,12),0,.42,(0,0,0),1,cv2.LINE_AA); return cv2.copyMakeBorder(np.vstack([b,t]),0,4,0,8,cv2.BORDER_CONSTANT)
with TP(6) as ex: TT=list(ex.map(one,I))
for k in range(0,len(TT),10):
    t=TT[k:k+10]; t+=[np.zeros_like(TT[0])]*((-len(t))%2); cv2.imwrite(f"{out}_{k//10}.jpg",np.vstack([np.hstack(t[j:j+2]) for j in range(0,len(t),2)])[...,::-1],[1,90])
print(len(TT),"places")
