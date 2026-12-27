"""sheets.py TABLE.csv OUT_%d.jpg [n=96] [start=0] [size=12] [cols=8]: contact sheets of the strongest places of runcells.py (from the stored cells); number = line in the sorted table"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,numpy as np,pandas as pd,cv2; ME=os.path.dirname(os.path.abspath(__file__)); cv2.setNumThreads(1)
def tile(img,r,c,size,px,label):
    h=int(size*5); q=cv2.copyMakeBorder(img,h,h,h,h,cv2.BORDER_CONSTANT)[r:r+2*h,c:c+2*h]; m=max(np.median(q.max(2)[q.max(2)>0]) if (q>0).any() else 1,10); q=np.clip(q.astype(np.float32)*min(130./m,3.5),0,255).astype(np.uint8); t=cv2.resize(q,(px,px),interpolation=cv2.INTER_CUBIC); k=px//2
    for a,b in (((k,0),(k,9)),((k,px-9),(k,px)),((0,k),(9,k)),((px-9,k),(px,k))): cv2.line(t,a,b,(255,0,255),1)
    cv2.rectangle(t,(0,0),(int(6.1*len(label))+4,12),(255,255,255),-1); cv2.putText(t,label,(2,10),cv2.FONT_HERSHEY_SIMPLEX,.34,(0,0,0),1,cv2.LINE_AA); return cv2.copyMakeBorder(t,1,1,1,1,cv2.BORDER_CONSTANT)
def make(T,out,cols=8,rows=6,size=12,px=226):
    P={}
    for (y,e,n),g in T.groupby(["year","cE","cN"]):
        a=cv2.imread(f"{ME}/cells/{y}_{e}_{n}.jpg")
        for r in g.itertuples(): P[r.Index]=tile(a,int(r.row),int(r.col),size,px,f"{r.Index} {y} z{r.z:.1f}")
    L=[P[i] for i in T.index]; k=cols*rows; F=[]
    for s in range(0,len(L),k):
        q=L[s:s+k]; q+=[np.full_like(q[0],255)]*((-len(q))%cols); f=out%(s//k); cv2.imwrite(f,np.vstack([np.hstack(q[i:i+cols]) for i in range(0,len(q),cols)]),[cv2.IMWRITE_JPEG_QUALITY,88]); F.append(f)
    return F
if __name__=="__main__":
    opt=dict(a.split("=") for a in sys.argv[3:]); T=pd.read_csv(sys.argv[1]); T=T[T.on==1] if "on" in T else T; T=T.sort_values("z",ascending=False).reset_index(drop=True); a=int(opt.get("start",0)); n=int(opt.get("n",96)); print(make(T.iloc[a:a+n],sys.argv[2],size=float(opt.get("size",12)),cols=int(opt.get("cols",8))))
