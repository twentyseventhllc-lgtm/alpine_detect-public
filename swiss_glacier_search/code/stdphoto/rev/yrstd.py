"""yrstd.py LIST.csv OUT_PREFIX [FROM TO | i,i,i] [size=5] [wide=16] [px=112] [boost=1.6]: things of the 25 cm search on ALL countrywide photos of their place (no painted tests): wide view of the find | the find | every other year, newest first. LIST needs E,N,photo; label = list index"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,fastread; from concurrent.futures import ThreadPoolExecutor as TP
o=dict(a.split("=",1) for a in sys.argv[1:] if "=" in a); a_=[a for a in sys.argv[1:] if "=" not in a]; L=pd.read_csv(a_[0]); out=a_[1]; SZ,WD,Z,B=float(o.get("size",5)),float(o.get("wide",16)),int(o.get("px",112)),float(o.get("boost",1.6))
I=[int(v) for v in a_[2].split(",") if v] if len(a_)==3 else list(range(int(a_[2]),min(int(a_[3]),len(L)))) if len(a_)==4 else list(range(len(L)))
T=pd.read_csv(S+"/search/stdphoto/tiles.csv"); D={}
for r in T.itertuples(): D.setdefault((r.tE,r.tN),{})[int(r.year)]=r.href
def get(E,N,h,y):
    k=(int(E//1000),int(N//1000)); u=D.get(k,{}).get(y)
    if u is None: return None
    e0,n0,e1,n1=max(E-h,k[0]*1000),max(N-h,k[1]*1000),min(E+h,k[0]*1000+1000),min(N+h,k[1]*1000+1000)
    for _ in range(3):
        try: d=fastread.read(u,e0,n0,e1,n1,conns=2); break
        except Exception as x: d=None
    if d is None: return None
    x=d["img"][...,:3]; W=int(round(2*h/.1)); A=np.zeros((W,W,3),np.uint8); a,b=int(round((N+h-d["N1"])/.1)),int(round((d["E0"]-(E-h))/.1)); hh,w=x.shape[:2]; a2,b2=max(a,0),max(b,0); x=x[a2-a:min(hh,W-a),b2-b:min(w,W-b)]; A[a2:a2+x.shape[0],b2:b2+x.shape[1]]=x; return A
def look(A,size,h):
    if A is None or A.max()==0: return np.full((Z,Z,3),40,np.uint8)
    f=A.astype(np.float32); w=f.reshape(-1,3); w=w[w.max(1)>4]; md=np.maximum(np.median(w,0),1) if len(w) else np.ones(3)*100; l=md.mean(); y=f/l*118*.35+f/md*118*.65; g=y.mean(2,keepdims=True); z=g+(y-g)*B; c=A.shape[0]//2; k=int(round(size/2/.1)); q=z[c-k:c+k,c-k:c+k]
    return cv2.resize(np.clip(q,0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_CUBIC if size<Z*.1 else cv2.INTER_AREA)
def one(i):
    r=L.iloc[i]; E,N=float(r.E),float(r.N); y0=int(str(r.photo)[:4]); Y=[y0]+sorted([y for y in D.get((int(E//1000),int(N//1000)),{}) if y!=y0],reverse=True)[:4]; h=max(SZ,WD)/2+.6; P=[get(E,N,h if k==0 else SZ/2+3,y) for k,y in enumerate(Y)]
    t=[look(P[0],WD,h)]+[look(p,SZ,h) for p in P]; t+=[np.zeros((Z,Z,3),np.uint8)]*(6-len(t)); t=np.hstack([cv2.copyMakeBorder(q,0,0,0,2,cv2.BORDER_CONSTANT) for q in t]); b=np.full((13,t.shape[1],3),235,np.uint8); cv2.putText(b,f"{i}  {E:.1f}/{N:.1f}  "+" ".join(str(y)[2:] for y in Y),(2,10),0,.36,(0,0,0),1,cv2.LINE_AA); return cv2.copyMakeBorder(np.vstack([b,t]),0,4,0,8,cv2.BORDER_CONSTANT)
with TP(10) as ex: TT=list(ex.map(one,I))
for k in range(0,len(TT),33):
    t=TT[k:k+33]; t+=[np.zeros_like(TT[0])]*((-len(t))%3); cv2.imwrite(f"{out}_{k//33}.jpg",np.vstack([np.hstack(t[j:j+3]) for j in range(0,len(t),3)])[...,::-1],[1,90])
print(len(TT),"things",(len(TT)+32)//33,"pictures")
