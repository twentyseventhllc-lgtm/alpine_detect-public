"""infer.py: the trained network on pictures of any size.
    F=Finder('w/NAME.pt'); z=F.heat(img,valid) -> numbers (logits) every 40 cm (H/4,W/4), places without a picture = -99;   peaks(z) -> list of (row, col in 10 cm pixels, number), strongest first, at least 1.2 m apart
    describe(img,valid,row,col) -> extent, area, colour and brightness of the thing against its surroundings"""
import os; os.environ.setdefault("OMP_NUM_THREADS","1"); os.environ.setdefault("MALLOC_MMAP_THRESHOLD_","4000000000"); os.environ.setdefault("MALLOC_TRIM_THRESHOLD_","8000000000")
import sys; ME=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,ME); sys.dont_write_bytecode=True
import numpy as np,cv2; cv2.setNumThreads(1); import torch, torch.nn.functional as TF; torch.set_num_threads(int(os.environ["OMP_NUM_THREADS"])); from net import *
def level(img,z=None):
    """logarithm of the local brightness: median over about 20 m on a 1.6 m grid (same as in feed.py); z = pixels without a picture"""
    b=cv2.resize(cv2.transform(img,np.float32([[1/3,1/3,1/3]])),(img.shape[1]//16,img.shape[0]//16),interpolation=cv2.INTER_AREA)
    if b.ndim==3: b=b[...,0]
    k=b<2
    if k.any() and not k.all(): b=b.copy(); b[k]=np.median(b[~k])
    k=min(13,(min(b.shape)-1)|1); q=cv2.blur(cv2.medianBlur(b.astype(np.uint8),k).astype(np.float32),(3,3)); return np.log(np.maximum(q,6.)+6.)
def fill(img,valid):
    """black places without a picture get the brightness of their surroundings (coarse medians), so that no false edges appear"""
    if valid.all(): return img
    h,w=valid.shape; f=20; a=cv2.resize(img*valid[...,None].astype(np.uint8),(w//f+1,h//f+1),interpolation=cv2.INTER_AREA).astype(np.float32); v=cv2.resize(valid.astype(np.float32),(w//f+1,h//f+1),interpolation=cv2.INTER_AREA)
    for s in (2,6,20): A=cv2.GaussianBlur(a,(0,0),s); V=cv2.GaussianBlur(v,(0,0),s); k=v<.5; g=V>.02; n=A/np.maximum(V,1e-3)[...,None]; u=k&g; a[u]=(n*1.)[u]; v[u]=1.
    B=cv2.resize(a,(w,h),interpolation=cv2.INTER_LINEAR); out=img.copy(); out[~valid]=np.clip(B[~valid],0,255).astype(np.uint8); return out
LOG=np.log(np.arange(256)+6.).astype(np.float32)
class Finder:
    def __init__(s,f,ema=True):
        c=torch.load(f,weights_only=False,map_location="cpu"); m=build(c["cfg"]); m.load_state_dict(c["ema" if ema else "net"]); s.net=fuse(m).to(dtype=torch.bfloat16,memory_format=torch.channels_last).eval(); s.info={k:c.get(k) for k in("step","date","args","cfg")}
    def prep(s,img,valid=None):
        H,W=img.shape[:2]; h,w=(-H)%16,(-W)%16
        if valid is None: valid=img.max(2)>0
        img=fill(img,valid)
        if h or w: img=cv2.copyMakeBorder(img,0,h,0,w,cv2.BORDER_REFLECT_101)
        L=level(img); X=np.empty((4,)+img.shape[:2],np.float32); M=torch.nn.functional.interpolate(torch.from_numpy(L)[None,None],scale_factor=16,mode="bilinear",align_corners=False)[0,0].numpy(); a=cv2.LUT(img,LOG)
        for b in range(3): X[b]=(a[...,b]-M)*1.25
        X[3]=(M-4.6)*1.5; return X
    def refine(s,P,size=96,most=16,turns=8):
        """second look at the strongest places P of the last picture: crops of 9.6 m in 8 positions (turned and mirrored), mean of the 8 answers -> list (row, col, number of the second look, number of the first look), strongest first; places beyond the first `most` keep the first look minus 1"""
        if not P: return []
        X=s.X; h=size//2; Q=P[:most]; Y=np.stack([X[:,max(0,(int(r)//4)*4-h):(int(r)//4)*4+h,max(0,(int(c)//4)*4-h):(int(c)//4)*4+h] if h<=(int(r)//4)*4<=X.shape[1]-h and h<=(int(c)//4)*4<=X.shape[2]-h else s._pad(X,(int(r)//4)*4,(int(c)//4)*4,h) for r,c,_ in Q]); x=torch.from_numpy(Y); z=[]
        with torch.inference_mode():
            for k in range(turns):
                a=x.flip(3) if k&4 else x; a=torch.rot90(a,k&3,(2,3)); y=s.net(a.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)).float()[:,0]; y=torch.rot90(y,-(k&3),(1,2)); y=y.flip(2) if k&4 else y; m=h//4; z.append(y[:,m-3:m+3,m-3:m+3].amax((1,2)).numpy())
        z=np.mean(z,0); R=[(r,c,float(v),w) for (r,c,w),v in zip(Q,z)]+[(r,c,w-1.,w) for r,c,w in P[most:]]; return sorted(R,key=lambda p:-p[2])
    def _pad(s,X,r,c,h):
        q=np.pad(X[:,max(0,r-h):r+h,max(0,c-h):c+h],((0,0),(max(0,h-r),max(0,r+h-X.shape[1])),(max(0,h-c),max(0,c+h-X.shape[2]))),mode="reflect"); return q
    def heat(s,img,valid=None,tta=1):
        H,W=img.shape[:2]; s.X=s.prep(img,valid); X=torch.from_numpy(s.X)[None]; z=0
        with torch.inference_mode():
            for k in range(tta):
                x=X.flip(3) if k&4 else X; x=torch.rot90(x,k&3,(2,3)); y=s.net(x.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)).float()[0,0]; y=torch.rot90(y,-(k&3),(0,1)); z=z+(y.flip(1) if k&4 else y)
        z=(z/tta).numpy()[:H//4,:W//4].copy()
        if valid is not None and not valid.all(): bad=cv2.dilate((cv2.resize(valid.astype(np.uint8),(z.shape[1],z.shape[0]),interpolation=cv2.INTER_AREA)<1).astype(np.uint8),np.ones((7,7),np.uint8))>0; z[bad]=-99.
        return z
    def batch(s,X):
        with torch.inference_mode(): return s.net(torch.from_numpy(X).to(torch.bfloat16).contiguous(memory_format=torch.channels_last)).float()[:,0].numpy()
def peaks(z,lo=-3.,rad=3,most=400):
    q=cv2.dilate(z,np.ones((2*rad+1,)*2,np.uint8)); y,x=np.nonzero((z>=q)&(z>lo)); o=np.argsort(-z[y,x])[:most]; R=[]
    for i in o:
        a,b=y[i],x[i]; w=z[max(0,a-1):a+2,max(0,b-1):b+2]; e=np.exp(np.clip(w-z[a,b],-9,0)); yy,xx=np.mgrid[max(0,a-1):max(0,a-1)+w.shape[0],max(0,b-1):max(0,b-1)+w.shape[1]]; r,c=float((yy*e).sum()/e.sum()*4+2),float((xx*e).sum()/e.sum()*4+2)
        if all((r-p[0])**2+(c-p[1])**2>12**2 for p in R): R.append((r,c,float(z[a,b])))
    return R
def describe(img,valid,row,col):
    """the thing at row, col: pixels that differ from the ground round it (ring of 1.6 to 3.5 m)"""
    r,c=int(round(row)),int(round(col)); y0,y1,x0,x1=max(0,r-35),min(img.shape[0],r+36),max(0,c-35),min(img.shape[1],c+36); a=cv2.GaussianBlur(img[y0:y1,x0:x1].astype(np.float32),(0,0),.6); v=valid[y0:y1,x0:x1]; yy,xx=np.mgrid[y0:y1,x0:x1]; d=np.hypot(yy-r,xx-c); ring=(d>16)&v
    if ring.sum()<200: return dict(extent=0.,area=0.,R=1.,G=1.,B=1.,bright=1.,colour=0.,ground=0.)
    g=np.median(a[ring],0); sd=1.4826*np.median(np.abs(a[ring]-g),0)+3.; D=np.sqrt((((a-g)/sd)**2).mean(2)); k=((D>2.2)&(d<14)&v).astype(np.uint8); n,lb,st,ce=cv2.connectedComponentsWithStats(k,8); m=np.zeros_like(k,bool)
    for i in range(1,n):
        if st[i,4]>=2 and d[lb==i].min()<6: m|=lb==i
    if m.sum()<2: m=d<2.5
    q=a[m].mean(0); y,x=np.nonzero(m); ext=float(np.hypot(np.ptp(y)+1,np.ptp(x)+1))*.1; rel=q/np.maximum(g,4.); b=float(q.mean()/max(g.mean(),4.)); cd=q/max(q.mean(),4)-g/max(g.mean(),4); return dict(extent=round(ext,2),area=round(float(m.sum())*.01,2),R=round(float(rel[0]),2),G=round(float(rel[1]),2),B=round(float(rel[2]),2),bright=round(b,2),colour=round(float(np.sqrt((cd**2).sum())),3),ground=round(float(g.mean()),0))
