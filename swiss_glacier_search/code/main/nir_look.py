"""nir_look.py: pictures of infrared spots: colour 6 m, colour 30 m, infrared composite 6 m"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2, json
from kry import read
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
def one(fid,E,N,label="",px=300):
    f=K[fid]; d=read(f["nrgb"],E-16,N-16,E+16,N+16); x=d["img"].astype(np.float32); r=d["res"]; v=x.max(2)>0
    if v.mean()<.3: return None
    def cut(y,size,interp):
        s=px/size; M=np.float32([[r*s,0,(d["E0"]-(E-size/2))*s],[0,r*s,((N+size/2)-d["N1"])*s]]); M[:,2]+=.5*r*s-.5; return cv2.warpAffine(y,M,(px,px),flags=interp)
    def st(y):
        lo=np.percentile(y[v],1,axis=0); hi=np.percentile(y[v],99.8,axis=0); return np.clip((y-lo*.7)/(hi-lo*.7)*255,0,255).astype(np.uint8)
    c=st(x[...,[1,2,3]]); n=st(x[...,[0,1,2]]); A=[cut(c,6,cv2.INTER_CUBIC),cut(c,30,cv2.INTER_AREA),cut(n,6,cv2.INTER_CUBIC)]
    for a in A[:2]:
        for p,q in (((px//2,0),(px//2,28)),((px//2,px-28),(px//2,px)),((0,px//2),(28,px//2)),((px-28,px//2),(px,px//2))): cv2.line(a,p,q,(255,0,255),1)
    a=np.hstack(A); cv2.rectangle(a,(0,0),(8*len(label)+8,18),(255,255,255),-1); cv2.putText(a,label,(4,13),cv2.FONT_HERSHEY_SIMPLEX,.42,(0,0,0),1,cv2.LINE_AA); return a
def sheet(rows,out,cols=2):
    P=[p for p in (one(*r) for r in rows) if p is not None]
    while len(P)%cols: P.append(np.full_like(P[0],255))
    cv2.imwrite(out,np.vstack([np.hstack(P[i:i+cols]) for i in range(0,len(P),cols)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90]); print(len(P),out)
if __name__=="__main__":
    import pandas as pd
    t=pd.read_csv(S+"/search/out/nir_ua_near.csv"); t["dist"]=np.hypot(t.E-2654826.5,t.N-1155272); g=t[(t.share<.06)&(t.nir_r>1.47)&(t.B<2)&(t.R<2.2)&(t.bgq<.72)].sort_values("nir_r",ascending=False)
    # one per place (5 m)
    keep=[]
    for r in g.itertuples():
        if all(np.hypot(r.E-k.E,r.N-k.N)>5 for k in keep): keep.append(r)
    print(len(g),"->",len(keep)); sheet([(r.flight,r.E,r.N,f"{i} {r.flight[15:19]} {r.E:.0f}/{r.N:.0f} q{r.nir_r:.2f} {r.length:.1f}x{r.width:.1f} d{r.dist:.0f}") for i,r in enumerate(keep[:24])],S+"/search/look/nir_near.jpg")
