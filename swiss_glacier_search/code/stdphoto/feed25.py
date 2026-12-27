"""feed25.py SECONDS [key=value ...]: paints training windows for the 25 cm photos ahead of time into a rotating store (O/ring/*.npy). Pattern: search/net/model/feed.py.
Ground: windows of 25.6 m from the raw blocks of real 25 cm photos (bands/, training blocks only, all years). Remains and harmless things: the layer sets of the present painter (lib/) put on with the sharpness, tone and noise of the 25 cm photo (style25.S25: colour and cover are blurred before they are put in, margin 9 pixels), and a share by the other painter (paintnet.py) with the same style.
Real people of the training blocks (glacier flights) turned into the look of the 25 cm photo with to25().
keys: real25=.05 real people on real 25 cm photos (Jungfraujoch, training block); hard=.5 share of the windows round hard false places (hard25/*.csv: mined by mine25.py), half of them mosaics of four; real=.08; other=.12; b=0 (share of windows seen through the 20 cm overview); seed; ahead; lead"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,time,glob,pickle; O="/data/glacier_work/search/stdphoto"; S="/data/glacier_work"; sys.dont_write_bytecode=True
sys.path[:0]=[O,S+"/search/net/model",S+"/search/net/paint"]
import numpy as np,cv2,pandas as pd; import feed as FD; from feed import level,level4,fill,photo,Lib,pickk,stonecolours,geo,KP,KH,VIS; from compose import *; import compose as CP; import paintnet as PN; PN._lib()
from style25 import style25,fid,to25,half,jpeg; from bands import Bands,on; from split import side as side_old
cv2.setNumThreads(1); W=256; NR=2048; PAD=14; RING=O+"/ring"
class S25(Style2):
    """style of the 25 cm photos for compose (interface of Style2)"""
    def __init__(s,year,rng,jitter=1.):
        q=style25(year,rng,jitter); s.s=q; s.PN=PN; s.sharp=None; s.sig=np.array([1.,1.,1.08])*q["sig"]; s.nsd=(q["NL"]/255.,q["NY"]*q["nk"]/255.); s.q=95
def put25(F0,row,col,it,cols,st,rng,shade=None,cast=None,lm=None,phi=1.):
    """compose.put with a margin of 9 pixels (blur 1.1 px and sharpening radius 2.4 px reach further than at the glacier flights); patches over the rim of F0 are refused, so F0 has a rim of its own"""
    m=9; h,w=it["L"].shape[1:]; oy,ox=it["off"]; r0,c0=row+oy-m,col+ox-m; r1,c1=r0+h+2*m,c0+w+2*m; H,W_=F0.shape[:2]
    if r0<0 or c0<0 or r1>H or c1>W_: return None
    L=np.pad(it["L"].astype(np.float32),((0,0),(m,m),(m,m))); L[0]=np.pad(it["L"][0].astype(np.float32),m,constant_values=1.); L[2]=np.pad(it["L"][2].astype(np.float32),m,constant_values=1.)
    blur=math.sqrt(max(float(st.sig.mean())**2-.25,0.)); L=np.stack([cv2.GaussianBlur(a,(0,0),blur,borderType=cv2.BORDER_REPLICATE) for a in L])
    A=F0[r0:r1,c0:c1]; Wy=st.light(np.clip(np.round(A),0,255).astype(np.uint8)); gl=np.median(Wy.reshape(-1,3),0); T0,T1,T2,cov=L[:4]; lmv=1. if lm is None else np.pad(lm,m+1,mode='edge')[r0-(row-NP//2)+m+1:r1-(row-NP//2)+m+1,c0-(col-NP//2)+m+1:c1-(col-NP//2)+m+1]; base=st.file(Wy); out=np.empty_like(A)
    for b in range(3):
        d=float(SKYV[b]); s=None if shade is None else float(shade[b])**(1/P); rg=min(.85*(gl[b]/(1. if shade is None else shade[b])/REF[b])**(1/P),.85); o=np.zeros(T0.shape,np.float32)
        for k,mt in enumerate(it["mats"]):
            q=4+3*k; v=cols.get(mt,cols[0])[b]; a=(max(float(v),1e-3)*phi)**(1/P); f=((1-d)*L[q]*lmv+(d+.03)*L[q+1]+rg*L[q+2]*(.35+.65*lmv)) if s is None else s*(L[q+1]+rg*L[q+2]); o+=a*f
        T=T0-lmv*(1-float(cast[b])**(1/P))*T1 if s is None else T2
        out[...,b]=np.maximum(np.maximum(Wy[...,b],0)**(1/P)*T+o,0)**P
    D=st.file(out)-base; D[np.abs(D)<.35]=0; N=A+st.sharpen(D.astype(np.float32)); N=N+st.grain(N,rng)*cov[...,None]; A[:]=np.clip(N,0,255); return cov,(r0,c0,r1,c1)
def label(lab,full,n,vis):
    """label every 40 cm of one painted thing; full = its cover 0..1 in pixels"""
    f=cv2.resize(full,(64,64),interpolation=cv2.INTER_AREA); near=cv2.dilate((f>.02).astype(np.uint8),np.ones((3,3),np.uint8))>0; lab[near&(lab==0)]=255; pos=(f>.30)|(f>=max(.08,.92*f.max())); lab[pos]=n if vis>VIS else 255
def paint_mine25(img,rng,lib,az,el,st,npos,nharm,avoid=()):
    F0=cv2.copyMakeBorder(img,PAD,PAD,PAD,PAD,cv2.BORDER_REFLECT_101).astype(np.float32); lab=np.zeros((64,64),np.uint8); pts=list(avoid); info=[]; pal=stonecolours(F0[PAD:-PAD,PAD:-PAD],st,rng) if nharm else None; n=0
    for j in range(npos+nharm):
        rem=j<npos; kind=pickk(rng,KP if rem else KH)
        for _ in range(12):
            r,c=rng.integers(16,W-16,2)
            if all((r-a)**2+(c-b)**2>38**2 for a,b in pts): break
        else: continue
        it=lib.get(kind,az,el,rng); R,C=r+PAD,c+PAD; r0,c0=max(26,min(W+2*PAD-26,R)),max(26,min(W+2*PAD-26,C)); pl,vc=lightplace(F0,r0,c0,st,rng); A0=F0[max(0,R-30):R+30,max(0,C-30):C+30].copy()
        if rem: cols,cl,how,wet=clothing(rng,kind)
        else:
            v=pal[rng.integers(len(pal))]/(1. if pl["shade"] is None else np.maximum(pl["shade"],.05)); v=np.clip(v,.04,.9); u=rng.random(); v=v*(np.exp(rng.normal(0,.15)) if u<.5 else np.exp(rng.uniform(-1.1,-.2)) if u<.85 else np.exp(rng.uniform(.1,.5))); v=v*np.exp(rng.normal(0,.05,3)); cols={0:np.clip(v,.02,.95)}; cl=""
        if not rem and kind=="flat" and rng.random()<.75:                               # a piece of the ground itself moved here; its cover is blurred like everything else
            L=it["L"]; m=9; h,w=L.shape[1]+2*m,L.shape[2]+2*m; H=F0.shape[0]; a,b=int(rng.integers(0,H-h)),int(rng.integers(0,H-w)); ya,xa=R+it["off"][0]-m,C+it["off"][1]-m
            if ya<0 or xa<0 or ya+h>H or xa+w>H: continue
            B=F0[a:a+h,b:b+w].copy(); cov=cv2.GaussianBlur(np.pad(L[3].astype(np.float32),m),(0,0),math.sqrt(max(float(st.sig.mean())**2-.25,0.))); q=F0[ya:ya+h,xa:xa+w]; q+=(B*float(np.exp(rng.normal(0,.12)))-q)*cov[...,None]; np.clip(q,0,255,out=q)
        else:
            o=put25(F0,R,C,it,cols,st,rng,phi=float(np.exp(rng.normal(0,.10))),**pl)
            if o is None: continue
            cov,box=o
        pts.append((r,c))
        if rem:
            full=np.zeros(F0.shape[:2],np.float32); full[box[0]:box[2],box[1]:box[3]]=cov; mx=float(full.max()); k=full>max(.10,min(.35,.5*mx)); inn=full[PAD:-PAD,PAD:-PAD]
            if not k.any() or mx<.10: lab[cv2.dilate((cv2.resize(inn,(64,64),interpolation=cv2.INTER_AREA)>0).astype(np.uint8),np.ones((3,3),np.uint8))>0]=255; continue
            d=F0[max(0,R-30):R+30,max(0,C-30):C+30]-A0; kk=k[max(0,R-30):R+30,max(0,C-30):C+30]; rms=float(np.sqrt((d[kk]**2).mean())); gs=float(A0.mean(2).std()); vis=rms/(6.+.6*gs); n+=1; label(lab,inn,n,vis); info.append((kind,cl,round(vis,2)))
    return np.clip(np.round(F0[PAD:-PAD,PAD:-PAD]),0,255).astype(np.uint8),lab,info
def paint_other25(img,fl,E,N,rng,npos,nh,sd):
    new,th,lb=PN.paint_window(img,dict(flight=fl,E0=E-W*.05,N1=N+W*.05,res=.1),rng,npos,nh,year_style=sd); lab=np.zeros((64,64),np.uint8); info=[]; R=[t for t in th if t["what"]=="remains"]
    if not R: return new,lab,info
    yy,xx=np.nonzero(lb==1); o=np.argmin([(yy-t["row"])**2+(xx-t["col"])**2 for t in R],0) if len(yy) else np.zeros(0,int); d=np.abs(new.astype(np.float32)-img); g=img.mean(2)
    for i,t in enumerate(R):
        k=o==i; r,c=t["row"],t["col"]
        if not k.any(): lab[max(0,r//4-2):r//4+3,max(0,c//4-2):c//4+3]=255; continue
        full=np.zeros((W,W),np.float32); full[yy[k],xx[k]]=1.; gs=float(g[max(0,r-30):r+30,max(0,c-30):c+30].std()); rms=float(np.sqrt((d[yy[k],xx[k]]**2).mean())); vis=rms/(6.+.6*gs); label(lab,full,i+1,vis); info.append((t["kind"],t["clothing"],round(vis,2)))
    return new,lab,info
class Ground25:
    """gives (window uint8, year, E, N of the middle, source, hard places or None, real people or None)"""
    def __init__(s,rng,hard=0.,real=0.,real25=0.): s.rng=rng; s.real25=real25; s.hard=hard; s.real=real; s.q=[]; s.t=0; s.keep={}; s.refresh()
    def refresh(s):
        s.B=Bands() if s.t==0 else s.B; s.B.I=pd.read_csv(O+"/bands/index.csv"); s.t=time.time(); s.H={}
        D=set(); s.DX=None
        if os.path.exists(O+"/hard25/drop.csv"): D={(int(a)//8,int(b)//8) for a,b in zip(*[pd.read_csv(O+"/hard25/drop.csv")[k] for k in("E","N")])}; s.DX=pd.read_csv(O+"/hard25/drop.csv")[["E","N"]].values      # real people and gear: not used as ground
        q=pd.read_csv(O+"/bands/skip.csv"); sk=set(zip(q.file,q.pos)); s.use=np.array([i for i,(f,p) in enumerate(zip(s.B.I.file,s.B.I.pos)) if (f,p) not in sk]); key={(f,int(p)):i for i,(f,p) in enumerate(zip(s.B.I.file,s.B.I.pos)) if (f,p) not in sk}          # skip.csv: bands at the places where living people are looked for (test); s.DP=D
        for f in sorted(glob.glob(O+"/hard25/places_*.csv")):
            for r in pd.read_csv(f).itertuples():
                i=key.get((r.file,int(r.pos)))
                if i is None or any((int(r.E)//8+a,int(r.N)//8+b) in D for a in(-1,0,1) for b in(-1,0,1)): continue
                s.H.setdefault(i,[]).append((int(r.row),int(r.col),float(r.w)))
        s.hi=np.array([i for i,h in s.H.items() if len(h)>=4]); s.hp=np.array([min(sum(sorted((q[2] for q in s.H[i]),reverse=True)[:12]),30.) for i in s.hi],float) if len(s.hi) else np.zeros(0); s.hp=s.hp/s.hp.sum() if len(s.hi) else s.hp
        if s.real>0 and not hasattr(s,"R"):
            Q=pd.read_csv(S+"/search/net/data/people_plain.csv"); Q=Q[(Q.kind=="person")&(Q.certainty>=.7)]; s.R={}
            for r in Q.itertuples():
                if side_old(r.E-.1,r.N-.1,.2)=="train" and os.path.exists(f"{S}/search/net/data/real/{r.window}.png"): s.R.setdefault((r.window,r.flight),[]).append((float(r.y),float(r.x),r.E,r.N))
    def person25(s):
        """real people on real 25 cm photos (Jungfraujoch, training block; people_cut.py)"""
        rng=s.rng
        if not hasattr(s,"R25"): q=pd.read_csv(O+"/people/train.csv"); s.R25=[(w,g) for w,g in q.groupby("window")]; s.p25=np.array([min(len(g),8) for _,g in s.R25],float); s.p25/=s.p25.sum()
        w,g=s.R25[rng.choice(len(s.R25),p=s.p25)]; a=cv2.imread(f"{O}/people/train/{w}.png")[...,::-1]; q=[(float(r.y),float(r.x)) for r in g.itertuples()]; y0,x0=q[rng.integers(len(q))]; ya,xa=int(np.clip(y0-rng.integers(16,W-16),0,640-W)),int(np.clip(x0-rng.integers(16,W-16),0,640-W)); r=g.iloc[0]; s.q.append((np.ascontiguousarray(a[ya:ya+W,xa:xa+W]),int(r.year),r.E0+(xa+W/2)*.1,r.N1-(ya+W/2)*.1,4,None,[(b-ya,c-xa) for b,c in q if 3<b-ya<W-3 and 3<c-xa<W-3]))
    def person(s):
        rng=s.rng; K=list(s.R); p=np.array([min(len(s.R[k]),5) for k in K],float); (win,fl)=K[rng.choice(len(K),p=p/p.sum())]; q=s.R[(win,fl)]; y=int(rng.choice([2017,2018,2019,2020,2021,2022,2023,2024,2025],p=[.04,.04,.04,.05,.05,.04,.36,.14,.24]))
        a=cv2.imread(f"{S}/search/net/data/real/{win}.png")[...,::-1]; h,w=a.shape[:2]; y0,x0,E,N=q[rng.integers(len(q))]; ya,xa=int(np.clip(y0-rng.integers(16,W-16),0,h-W)),int(np.clip(x0-rng.integers(16,W-16),0,w-W)); a=np.ascontiguousarray(a[ya:ya+W,xa:xa+W]); a=to25(a,fl,y,rng); s.q.append((a,y,E,N,2,None,[(b-ya,c-xa) for b,c,_,_ in q if 3<b-ya<W-3 and 3<c-xa<W-3]))
    def fillq(s):
        if time.time()-s.t>120: s.refresh()
        rng=s.rng; K=12
        if s.real>0 and s.R:
            for _ in range(rng.binomial(K,s.real)): s.person()
        if s.real25>0:
            for _ in range(rng.binomial(K,s.real25)): s.person25()
        nh=int(rng.binomial(K,s.hard)) if len(s.hi) else 0
        if nh:
            i=int(s.hi[rng.choice(len(s.hi),p=s.hp)]); b=s.B.get(i); h=s.H[i]; w=np.array([q[2] for q in h]); w=w/w.sum(); T=W//2
            for u in range(nh):
                if u%2==0:                                                              # mosaic of four strong false places of one band
                    m_=np.empty((W,W,3),np.uint8); sp=[]
                    for t,j in enumerate(rng.choice(len(h),4,replace=False,p=w)): q=h[j]; y,x=int(np.clip(q[0]-T//2+rng.integers(-44,45),0,512-T)),int(np.clip(q[1]-T//2+rng.integers(-44,45),0,10000-T)); a0,b0=(t//2)*T,(t%2)*T; m_[a0:a0+T,b0:b0+T]=s.B.window(b,y,x,T,T); sp.append((q[0]-y+a0,q[1]-x+b0))
                    s.q.append((m_,b["year"],b["E0"]+q[1]*.1,b["N1"]-q[0]*.1,3,sp,None))
                else: q=h[rng.choice(len(h),p=w)]; y,x=int(np.clip(q[0]-W//2+rng.integers(-95,96),0,512-W)),int(np.clip(q[1]-W//2+rng.integers(-95,96),0,10000-W)); s.q.append((s.B.window(b,y,x,W,W),b["year"],b["E0"]+(x+W/2)*.1,b["N1"]-(y+W/2)*.1,1,[(q[0]-y,q[1]-x)],None))
        i=int(s.use[rng.integers(len(s.use))]); b=s.B.get(i); n=K-nh
        for _ in range(n):
            for _ in range(20):
                y,x=int(rng.integers(0,512-W+1)),int(rng.integers(0,10000-W+1)); E,N=b["E0"]+(x+W/2)*.1,b["N1"]-(y+W/2)*.1
                if on(E,N): break
            else: continue
            if s.DX is not None and (np.abs(s.DX-np.array([E,N])).max(1)<16).any(): continue
            a=s.B.window(b,y,x,W,W)
            if (a[::7,::7].max(2)==0).mean()>.35: continue
            s.q.append((a,b["year"],E,N,0,None,None))
        rng.shuffle(s.q)
    def get(s):
        while len(s.q)<96: s.fillq()
        return s.q.pop()
_sun={}
def sunat(fl,E,N):
    k=(fl[:-6],int(E)//20000,int(N)//20000)
    if k not in _sun: _sun[k]=PL.sun(E,N,fl)
    return _sun[k]
def one(G,lib,rng,other=.12,bshare=0.,npos=None):
    w,yr,E,N,src,sp,ppl=G.get(); img,z=fill(np.ascontiguousarray(w)); fl=fid(yr,rng); u=rng.random(); npos=(0 if u<.10 else int(rng.integers(3,10))) if npos is None else npos; nh=int(rng.integers(0,6)); npos,nh=(min(npos,4),min(nh,2)) if ppl else (npos,nh)
    if not ppl and src!=3 and rng.random()<other: x,lab,info=paint_other25(img,fl,E,N,rng,min(npos,6),min(nh,3),style25(yr,rng))
    else: az,el=sunat(fl,E,N); x,lab,info=paint_mine25(img,rng,lib,az,el,S25(yr,rng),npos,nh,avoid=ppl if ppl else sp if sp else ())
    if z.any(): lab[cv2.dilate((cv2.resize(z.astype(np.float32),(64,64),interpolation=cv2.INTER_AREA)>0).astype(np.uint8),np.ones((5,5),np.uint8))>0]=255
    if src==3: lab[31:33]=255; lab[:,31:33]=255
    if ppl:
        yy,xx=np.mgrid[0:64,0:64]*4+1.5; D=np.stack([np.hypot(yy-a,xx-b) for a,b in ppl]); d=D.min(0); k=D.argmin(0); lab[(d>30)&(lab==0)]=255; lab[(d<=9)]=255; m=(d<=3.6)|((D<=D.reshape(len(ppl),-1).min(1)[:,None,None]+.01).any(0)); lab[m]=(k[m]+200).astype(np.uint8); info=info+[("real","",9.)]*len(ppl)
    if bshare and rng.random()<bshare: x=cv2.resize(half(np.ascontiguousarray(x)),None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
    elif rng.random()<.5: x=jpeg(np.ascontiguousarray(x))                               # the painted window goes through the JPEG step of the files
    if src!=3 and rng.random()<.25: x,lab=geo(x,lab,rng)
    x=photo(np.ascontiguousarray(x),rng,.8); k=int(rng.integers(8)); x=np.rot90(x[:,::-1] if k&4 else x,k&3); lab=np.rot90(lab[:,::-1] if k&4 else lab,k&3); x=np.ascontiguousarray(x); return x,(level4(x) if src==3 else level(x)),lab,info,src,sp is not None
def open_ring(mode="r+",n=NR):
    os.makedirs(RING,exist_ok=True); sh=dict(x=((n,W,W,3),np.uint8),m=((n,16,16),np.float32),y=((n,64,64),np.uint8),info=((n,8),np.float32),pos=((4,),np.int64)); R={}
    for k,(s,t) in sh.items():
        f=f"{RING}/{k}.npy"; R[k]=np.lib.format.open_memmap(f,mode="w+",dtype=t,shape=s) if mode=="w+" or not os.path.exists(f) else np.lib.format.open_memmap(f,mode=mode)
    return R
if __name__=="__main__":
    lim=float(sys.argv[1]); opt=dict(a.split("=") for a in sys.argv[2:]); rng=np.random.default_rng(int(opt.get("seed",time.time()))); R=open_ring("w+" if opt.get("new","0")=="1" else "r+"); lib=Lib(); G=Ground25(rng,float(opt.get("hard",0)),float(opt.get("real",.08)),float(opt.get("real25",0))); t0=time.time(); n=0; tl=t0; step=int(opt.get("step",1)); off=int(opt.get("off",0)); print("bands",len(G.B.I),"hard",sum(map(len,G.H.values())),"people",sum(map(len,getattr(G,"R",{}).values())),"library",sum(len(v) for v in lib.by.values()),flush=True)
    while time.time()-t0<lim and not os.path.exists(O+"/stop_feed"):
        if R["pos"][0]-R["pos"][1]>NR*float(opt.get("lead",.75)): time.sleep(.3); continue
        try: x,m,y,info,src,h=one(G,lib,rng,float(opt.get("other",.12)),float(opt.get("b",0)))
        except Exception as e: print("ERR",repr(e)[:200],flush=True); G.q=G.q[:-1]; continue
        p=int(R["pos"][0]); i=(p//step*step+off)%NR if step>1 else p%NR; R["x"][i]=x; R["m"][i]=m; R["y"][i]=y; R["info"][i]=(src,h,len(info),0,0,0,0,time.time()-t0); R["pos"][0]=p+1; n+=1
        if n%500==0: print(time.strftime("%H:%M:%S"),n,round(time.time()-t0),"s",round(500/(time.time()-tl),1),"windows/s; hard",sum(map(len,G.H.values())),flush=True); tl=time.time()
    print("END",n)
