"""t09_view.py: contact sheets from the kept pictures of the tuning cells. One spot = 14 m | 5 m (grey balance on the surroundings; colours as in the picture file)"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd; import t07_sample as t7, nirsweep3 as n3
from colscan import to_rgb
PX=190; _D={}
def pic(cell,fid,kind):
    k=(cell,fid,kind)
    if k not in _D:
        if len(_D)>6: _D.pop(next(iter(_D)))
        e,n=map(int,cell.split("_")); _D[k]=t7.cached(n3.K[fid][kind],e-6.,n-6.,e+206.,n+206.)
    return _D[k]
def chip(cell,fid,kind,E,N,label,sizes=(14,5)):
    d=pic(cell,fid,kind); x=to_rgb(d["img"],n3.bands(fid,kind)); r=d["res"]; c0,r0=int((E-d["E0"])/r),int((d["N1"]-N)/r); g=int(8/r); w=np.s_[max(0,r0-g):r0+g,max(0,c0-g):c0+g]; q=x[w]; v=d["valid"][w]; med=np.maximum(np.median(q[v],0) if v.any() else np.ones(3)*.4,.02); A=[]
    for size in sizes:
        s=PX/size; M=np.float32([[r*s,0,(d["E0"]-(E-size/2))*s],[0,r*s,((N+size/2)-d["N1"])*s]]); M[:,2]+=.5*r*s-.5; a=cv2.warpAffine(x,M,(PX,PX),flags=cv2.INTER_CUBIC); a=np.clip(a/med*.42,0,1)*255; A.append(a.astype(np.uint8).copy())
    h=PX//2
    for p,q in (((h,0),(h,14)),((h,PX-14),(h,PX)),((0,h),(14,h)),((PX-14,h),(PX,h))): cv2.line(A[0],p,q,(255,0,255),1)
    t=np.hstack(A); t[:,PX-1:PX+1]=0; cv2.rectangle(t,(0,0),(int(6.6*len(label))+6,14),(255,255,255),-1); cv2.putText(t,label,(3,11),cv2.FONT_HERSHEY_SIMPLEX,.36,(0,0,0),1,cv2.LINE_AA); return t
def sheet(T,kinds,out,cols=5):
    P=[]
    for i,r in enumerate(T.itertuples()):
        kind="rgb" if ":rgb" in str(kinds.get((r.cell,)) or kinds.get(r.cell)) else "nrgb"; P.append(chip(r.cell,r.flight,kind,r.E,r.N,f"{i} {r.cls[:4]} s{r.s:.2f} z{r.z:.0f} a{r.area:.2f} b{r.bright:.1f} n{r.n15} {r.net:.1f}"))
    while len(P)%cols: P.append(np.full((PX,PX*2,3),255,np.uint8))
    P=[cv2.copyMakeBorder(t,2,2,2,2,cv2.BORDER_CONSTANT,value=(0,0,0)) for t in P]; cv2.imwrite(out,np.vstack([np.hstack(P[i:i+cols]) for i in range(0,len(P),cols)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,88])
def load(t):
    T=pd.read_csv(S+f"/search/score/colour/out/smp_{t}_colour.csv"); D=pd.read_csv(S+f"/search/score/colour/out/smp_{t}_cells.csv"); D=D[D.part=="colour"]; return T,{f"{a}_{b}":f for a,b,f in zip(D.e,D.n,D.flight)},D.km.sum()
if __name__=="__main__":
    tag,expr,n,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]; T,kd,km=load(tag); q=T.query(expr); print(len(q),"spots,",round(len(q)/km,1),"per km2"); q=q.sample(min(n,len(q)),random_state=1).sort_values("cell").reset_index(drop=True); sheet(q,kd,S+"/search/score/colour/look/"+out); print(q[["cell","cls","area","s","z","hue","net","R","G","B","bright","n15","opp","clut","NIR"]].to_string())
