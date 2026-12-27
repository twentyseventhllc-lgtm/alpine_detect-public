"""feed.py SECONDS [key=value ...]: paints training windows ahead of time into a rotating store (ring/*.npy), so that the training never waits.
Windows of 256 x 256 pixels (25.6 m) from whole training cells (cells/) and from the 64 m windows of the data helper; remains (mine from render.py / compose.py, and the other painter paintnet.py when it is there) and harmless things painted with the same steps; then random changes of tone, colour, blur, sharpening, noise, JPEG, turning.
Store: x (N,256,256,3) uint8 picture, m (N,16,16) logarithm of the local brightness, y (N,64,64) uint8 label every 40 cm: 0 nothing, 1.. number of the painted remains, 255 does not count; info (N,8)
hard=.6: windows round the false things of hard/*.csv are taken more often (share of the windows of a cell); fly=.4: share of the draws that take four strong false places of one of the further cells (hardp/*.pkl of minefly.py); win=.45: share of the other draws from the 64 m windows; real=.12 real people of the training blocks"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,time,glob,pickle; sys.path.insert(0,os.path.dirname(os.path.abspath(__file__))); from compose import *; import pandas as pd
from split import side
RING=ME+"/ring"; NR=2048; W=256
def open_ring(mode="r+",n=NR):
    os.makedirs(RING,exist_ok=True); sh=dict(x=((n,W,W,3),np.uint8),m=((n,16,16),np.float32),y=((n,64,64),np.uint8),info=((n,8),np.float32),pos=((4,),np.int64)); R={}
    for k,(s,t) in sh.items():
        f=f"{RING}/{k}.npy"
        if mode=="w+" or not os.path.exists(f): R[k]=np.lib.format.open_memmap(f,mode="w+",dtype=t,shape=s)
        else: R[k]=np.lib.format.open_memmap(f,mode=mode)
    return R
def level(img):
    """logarithm of the local brightness: median over about 20 m on a 1.6 m grid; places without a picture (black) take the value of their surroundings"""
    b=cv2.resize(cv2.transform(img,np.float32([[1/3,1/3,1/3]])),(img.shape[1]//16,img.shape[0]//16),interpolation=cv2.INTER_AREA)
    if b.ndim==3: b=b[...,0]
    z=b<2
    if z.any() and not z.all(): b=b.copy(); b[z]=np.median(b[~z])
    k=min(13,(min(b.shape)-1)|1); q=cv2.blur(cv2.medianBlur(b.astype(np.uint8),k).astype(np.float32),(3,3)); return np.log(np.maximum(q,6.)+6.)
def level4(img):
    """the same for a mosaic of four pieces: every piece with its own brightness"""
    h=img.shape[0]//2; return np.vstack([np.hstack([level(np.ascontiguousarray(img[a:a+h,b:b+h])) for b in (0,h)]) for a in (0,h)])
def fill(img,valid=None):
    """black places without a picture get the brightness of their surroundings"""
    if valid is None:
        z=img.max(2)<=12
        z=cv2.morphologyEx(z.astype(np.uint8),cv2.MORPH_OPEN,np.ones((15,15),np.uint8))>0 if z.any() else z                          # small dark shadows are no holes in the picture
    else: z=~valid
    if z.any() and z.mean()<1: img=img.copy(); img[z]=np.median(img[~z][::97],0).astype(np.uint8)
    return img,z
def tonelut(rng,s=1.):
    g=np.exp(rng.normal(0,.16*s)); k=np.exp(rng.normal(0,.10*s)); o=rng.normal(0,.012*s); v=np.arange(256)/255.; L=[]
    c=rng.random()<.5; a=rng.normal(0,.10*s) if c else 0.
    for b in range(3): t=np.clip(v,0,1)**(g*np.exp(rng.normal(0,.03*s)))*k*np.exp(rng.normal(0,.045*s))+o; t=t+a*(t-.5)*(1-np.abs(2*t-1)); L.append(np.clip(np.where(t>.9,.9+.1*(1-np.exp(-(t-.9)/.1)),t),0,1)*255)
    return np.stack(L,-1).astype(np.float32)[None]
def photo(img,rng,strength=1.):
    """random changes of the whole window: tone, colour, blur, sharpening, noise, JPEG"""
    if rng.random()<.25: return img
    x=img
    if rng.random()<.75: x=cv2.LUT(x,tonelut(rng,strength)[0][:,None].transpose(1,0,2)).astype(np.float32)
    x=x.astype(np.float32)
    if rng.random()<.4: f=float(np.exp(rng.normal(0,.28*strength))); m=x.mean(2,keepdims=True); x=m+(x-m)*f
    u=rng.random()
    if u<.25: x=cv2.GaussianBlur(x,(0,0),rng.uniform(.3,.85))
    elif u<.5: r=rng.uniform(.8,2.2); x=x+rng.uniform(.2,1.1)*(x-cv2.GaussianBlur(x,(0,0),r))
    if rng.random()<.45:
        n=rng.standard_normal(x.shape,dtype=np.float32); n=cv2.GaussianBlur(n,(0,0),rng.uniform(.3,.8)); n=n/n.std()*float(np.exp(rng.uniform(np.log(.7),np.log(5.)))); c=rng.uniform(.2,.9); x=x+c*n.mean(2,keepdims=True)*1.7+(1-c)*n
    x=np.clip(x,0,255).astype(np.uint8)
    if rng.random()<.25: x=cv2.imdecode(cv2.imencode(".jpg",x,[cv2.IMWRITE_JPEG_QUALITY,int(rng.integers(80,98)),cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111 if rng.random()<.75 else 0x221111])[1],1)          # seldom, and mostly with full colour resolution: halved colour (the normal case of OpenCV) hides small coloured stones that the raw files show
    return x
class Lib:
    def __init__(s,pat=ME+"/lib/*.pkl"): s.pat=pat; s.f=set(); s.by={}; s.load()
    def load(s):
        for f in sorted(glob.glob(s.pat)):
            if f in s.f: continue
            try: L=pickle.load(open(f,"rb"))
            except Exception: continue
            s.f.add(f)
            for it in L: s.by.setdefault(it["kind"],[]).append((fold(it["az"]),it["el"],it))
        s.ix={k:np.array([(a,e) for a,e,_ in v]) for k,v in s.by.items()}
    def get(s,kind,az,el,rng):
        X=s.ix[kind]; ok=np.flatnonzero((np.abs(X[:,0]-fold(az))<9)&(np.abs(X[:,1]-el)<7)); ok=ok if len(ok)>5 else np.arange(len(X)); return match(s.by[kind][ok[rng.integers(len(ok))]][2],az)[0]
OTHER=.08; VIS=.75
KP=(("whole",.24),("half",.24),("bundle",.24),("torn",.15),("stand",.13)); KH=(("round",.35),("angular",.35),("flat",.30))
def pickk(rng,K): p=np.array([v for _,v in K]); return K[rng.choice(len(K),p=p/p.sum())][0]
def stonecolours(F0,st,rng):
    """light of small places of the window that differ in brightness from their surroundings (stones, dirt) -> y values"""
    r,c=rng.integers(20,W-20,(2,24)); g=st.light(np.clip(cv2.GaussianBlur(F0,(0,0),1.),0,255).astype(np.uint8)); v=g[r,c]; m=v.mean(1); k=(m>.10)&(m<.85); return v[k] if k.any() else np.array([[.33,.34,.32]])
def paint_mine(F0,rng,lib,az,el,st,npos,nharm,avoid=()):
    """paints into the float window F0; -> label map (every 40 cm), list of (kind, clothing, contrast)"""
    lab=np.zeros((64,64),np.uint8); pts=list(avoid); info=[]; pal=stonecolours(F0,st,rng) if nharm else None; n=0
    for j in range(npos+nharm):
        rem=j<npos; kind=pickk(rng,KP if rem else KH)
        for _ in range(12):
            r,c=rng.integers(16,W-16,2)
            if all((r-a)**2+(c-b)**2>38**2 for a,b in pts): break
        else: continue
        it=lib.get(kind,az,el,rng); r0,c0=max(26,min(W-26,r)),max(26,min(W-26,c)); pl,vc=lightplace(F0,r0,c0,st,rng); tex=None
        if rem: cols,cl,how,wet=clothing(rng,kind)
        else:
            v=pal[rng.integers(len(pal))]/(1. if pl["shade"] is None else np.maximum(pl["shade"],.05)); v=np.clip(v,.04,.9); u=rng.random(); v=v*(np.exp(rng.normal(0,.15)) if u<.5 else np.exp(rng.uniform(-1.1,-.2)) if u<.85 else np.exp(rng.uniform(.1,.5))); v=v*np.exp(rng.normal(0,.05,3)); cols={0:np.clip(v,.02,.95)}; cl=""
        B=None
        if not rem and kind=="flat" and rng.random()<.75:                          # a piece of the ground itself moved here
            h,w=it["L"].shape[1:]; h,w=h+6,w+6; a,b=int(rng.integers(0,W-h)),int(rng.integers(0,W-w)); B=F0[a:a+h,b:b+w].copy()
        old=F0.copy() if False else None; y,x=r,c
        A0=F0[max(0,r-30):r+30,max(0,c-30):c+30].copy()
        if B is not None:
            L=it["L"]; m=3; ya,xa=r+it["off"][0]-m,c+it["off"][1]-m; h,w=B.shape[:2]
            if ya<0 or xa<0 or ya+h>W or xa+w>W: continue
            cov=np.pad(L[3].astype(np.float32),m); q=F0[ya:ya+h,xa:xa+w]; D=(B*float(np.exp(rng.normal(0,.12)))-q)*cov[...,None]; D=st.sharpen(D.astype(np.float32)); q+=D; np.clip(q,0,255,out=q); box=(ya,xa,ya+h,xa+w)
        else:
            o=put(F0,r,c,it,cols,st,rng,phi=float(np.exp(rng.normal(0,.10))),**pl)
            if o is None: continue
            cov,box=o
        pts.append((r,c))
        if rem:
            A1=F0[max(0,r-30):r+30,max(0,c-30):c+30]; full=np.zeros((W,W),np.float32); full[box[0]:box[2],box[1]:box[3]]=cov; k=full>.35
            if not k.any(): continue
            d=(F0[max(0,r-30):r+30,max(0,c-30):c+30]-A0); kk=k[max(0,r-30):r+30,max(0,c-30):c+30]; rms=float(np.sqrt((d[kk]**2).mean())); gs=float(A0.mean(2).std()); f=cv2.resize(full,(64,64),interpolation=cv2.INTER_AREA); vis=rms/(6.+.6*gs); n+=1; pos=(f>.30)|(f>=max(.12,.92*f.max())); near=cv2.dilate((f>.02).astype(np.uint8),np.ones((3,3),np.uint8))>0; lab[near&(lab==0)]=255; lab[pos]=n if vis>VIS else 255; info.append((kind,cl,round(vis,2)))
    return lab,info
def geo(img,lab,rng):
    """turned by any angle and slightly scaled (mirrored at the rim)"""
    a=rng.uniform(0,360); s=rng.uniform(.88,1.14); M=cv2.getRotationMatrix2D((W/2-.5,W/2-.5),a,s); x=cv2.warpAffine(img,M,(W,W),flags=cv2.INTER_CUBIC if rng.random()<.7 else cv2.INTER_LINEAR,borderMode=cv2.BORDER_REFLECT_101); M2=cv2.getRotationMatrix2D((31.5,31.5),a,s); return x,cv2.warpAffine(lab,M2,(64,64),flags=cv2.INTER_NEAREST,borderMode=cv2.BORDER_CONSTANT,borderValue=255)
class Ground:
    """gives (window uint8, flight, E, N of the middle, source number, hard spot or None)"""
    def __init__(s,rng,hard=0.,perc=8,real=0.): s.rng=rng; s.hard=hard; s.real=real; s.perc=perc; s.q=[]; s.t=0; s.PF=set(); s.PC=[]; s.fly=0.; s.win=.45; s.refresh()
    def refresh(s):
        X=pd.read_csv(ME+"/cells/index.csv"); X=X[[side(a,b)=="train" for a,b in zip(X.E,X.N)]]; X=X[X.valid>.5].reset_index(drop=True); s.X=X; s.H={}
        for f in sorted(glob.glob(ME+"/hard/*.csv")):
            for r in pd.read_csv(f).itertuples(): s.H.setdefault((int(r.year),int(r.cE),int(r.cN)),[]).append((int(r.row),int(r.col),float(r.w)))
        f=S+"/search/net/data/windows.csv"; s.D=pd.read_csv(f) if os.path.exists(f) else pd.DataFrame(columns=["set"]); s.D=s.D[(s.D.set=="train")&(s.D.valid>.97)].reset_index(drop=True); s.t=time.time()
        f=S+"/search/net/data/people_plain.csv"; s.R={}
        if os.path.exists(f) and s.real>0:
            Q=pd.read_csv(f); Q=Q[(Q.kind=="person")&(Q.certainty>=.7)]
            for r in Q.itertuples():
                if side(r.E-.1,r.N-.1,.2)=="train" and os.path.exists(f"{S}/search/net/data/real/{r.window}.png"): s.R.setdefault((r.window,r.flight),[]).append((float(r.y),float(r.x),r.E,r.N))
        for f in sorted(glob.glob(ME+"/hardp/*.pkl")):                                 # pictures of the strongest false places of further cells (minefly.py)
            if f in s.PF: continue
            s.PF.add(f)
            for c in pickle.load(open(f,"rb")): c["f"]=os.path.basename(f); s.PC.append(c)
        s.DROP=set()
        if os.path.exists(ME+"/hardp/drop.csv"): s.DROP={(round(a),round(b)) for a,b in zip(*[pd.read_csv(ME+"/hardp/drop.csv")[k] for k in("E","N")])}          # real people and gear: not used as ground
        w=np.array([1.+min(sum(h[2] for h in s.H.get((r.year,r.E,r.N),[])),25)*.25 for r in X.itertuples()]) if s.hard else np.ones(len(X)); yw=X.year.map(1/X.year.value_counts()).values; s.p=w*yw/np.sum(w*yw)
    def fillq(s):
        if time.time()-s.t>120: s.refresh()
        rng=s.rng
        if s.R and rng.random()<s.real*4:                                             # real people of the training blocks: windows round one of them
            K=list(s.R); p=np.array([min(len(s.R[k]),5) for k in K],float); (win,fl)=K[rng.choice(len(K),p=p/p.sum())]; q=s.R[(win,fl)]; a=cv2.imread(f"{S}/search/net/data/real/{win}.png")[...,::-1]; h,w=a.shape[:2]; y0,x0,E,N=q[rng.integers(len(q))]
            for _ in range(2):
                y,x=int(np.clip(y0-rng.integers(16,W-16),0,h-W)),int(np.clip(x0-rng.integers(16,W-16),0,w-W)); s.q.append((a[y:y+W,x:x+W],fl,E,N,2,None,[(b-y,c-x) for b,c,_,_ in q if 3<b-y<W-3 and 3<c-x<W-3]))
        if s.PC and rng.random()<s.fly:                                               # mosaics of four strong false places of one cell
            c=s.PC[rng.integers(len(s.PC))]; ok=[i for i,p in enumerate(c["places"]) if not any(abs(p[2]-a)<6 and abs(p[3]-b)<6 for a,b in s.DROP)]
            if len(ok)>=4:
                z=np.array([c["places"][i][4] for i in ok]); w=np.exp(np.clip((z-z.max())*.35,-2.5,0)); T=W//2
                for _ in range(2):
                    m_=np.empty((W,W,3),np.uint8); sp=[]
                    for t,j in enumerate(rng.choice(ok,4,replace=False,p=w/w.sum())): g=cv2.imdecode(np.frombuffer(c["jpg"][j],np.uint8),1)[...,::-1]; y,x=rng.integers(0,216-T+1,2); a0,b0=(t//2)*T,(t%2)*T; m_[a0:a0+T,b0:b0+T]=g[y:y+T,x:x+T]; sp.append((108-y+a0,108-x+b0))
                    s.q.append((m_,c["flight"],c["E"]+100.,c["N"]+100.,3,sp,None))
        elif len(s.D)>50 and rng.random()<s.win:
            for _ in range(2):
                r=s.D.iloc[rng.integers(len(s.D))]; a=cv2.imread(f"{S}/search/net/data/{r.file}")[...,::-1]; h,w=a.shape[:2]
                for _ in range(4): y,x=int(rng.integers(0,h-W+1)),int(rng.integers(0,w-W+1)); s.q.append((a[y:y+W,x:x+W],r.flight,r.E0+(x+W/2)*.1,r.N1-(y+W/2)*.1,0,None,None))
        else:
            r=s.X.iloc[rng.choice(len(s.X),p=s.p)]; a=cv2.imread(f"{ME}/cells/{r.year}_{r.E}_{r.N}.jpg")[...,::-1]; n=a.shape[0]; h=s.H.get((int(r.year),int(r.E),int(r.N)),[]) if s.hard else []; k=s.perc; k1=min(int(round(k*s.hard)),len(h)*2)
            if k1: w=np.array([q[2] for q in h]); I=rng.choice(len(h),k1,p=w/w.sum())
            for i in range(k):
                sp=None
                if i<k1 and len(h)>=4:
                    J=rng.choice(len(h),4,replace=False,p=w/w.sum()); m_=np.empty((W,W,3),np.uint8); sp=[]; T=W//2
                    for t,j in enumerate(J): q=h[j]; y,x=[int(np.clip(v-T//2+rng.integers(-44,45),0,n-T)) for v in q[:2]]; a0,b0=(t//2)*T,(t%2)*T; m_[a0:a0+T,b0:b0+T]=a[y:y+T,x:x+T]; sp.append((q[0]-y+a0,q[1]-x+b0))
                    s.q.append((m_,r.flight,r.E+100.,r.N+100.,3,sp,None)); continue
                if i<k1: q=h[I[i]]; y,x=[int(np.clip(v-W//2+rng.integers(-95,96),0,n-W)) for v in q[:2]]; sp=(q[0]-y,q[1]-x)
                else: y,x=int(rng.integers(0,n-W+1)),int(rng.integers(0,n-W+1))
                w_=a[y:y+W,x:x+W]
                if (w_[::7,::7].max(2)==0).mean()>.35: continue
                s.q.append((w_,r.flight,r.E-6+(x+W/2)*.1,r.N+206-(y+W/2)*.1,1,sp,None))
        rng.shuffle(s.q)
    def get(s):
        while len(s.q)<24: s.fillq()
        return s.q.pop()
_sun={}
def sunat(fl,E,N):
    k=(fl,int(E)//5000,int(N)//5000)
    if k not in _sun: _sun[k]=PL.sun(E,N,fl)
    return _sun[k]
PN=None
try:
    sys.path.insert(1,S+"/search/net/paint")
    if os.path.exists(S+"/search/net/paint/styles.json"): import paintnet as PN; PN._lib()
except Exception as e: print("other painter not ready",repr(e)[:100]); PN=None
def paint_other(img,fl,E,N,rng,npos,nh):
    """windows painted by the other painter; its label turned into the 40 cm label with one number for each thing"""
    new,th,lb=PN.paint_window(img,dict(flight=fl,E0=E-W*.05,N1=N+W*.05,res=.1),rng,npos,nh); lab=np.zeros((64,64),np.uint8); info=[]; R=[t for t in th if t["what"]=="remains"]
    if not R: return new,lab,info
    yy,xx=np.nonzero(lb==1); o=np.argmin([(yy-t["row"])**2+(xx-t["col"])**2 for t in R],0) if len(yy) else np.zeros(0,int); d=np.abs(new.astype(np.float32)-img); g=img.mean(2)
    for i,t in enumerate(R):
        k=o==i
        if not k.any(): continue
        full=np.zeros((W,W),np.float32); full[yy[k],xx[k]]=1.; f=cv2.resize(full,(64,64),interpolation=cv2.INTER_AREA); r,c=t["row"],t["col"]; gs=float(g[max(0,r-30):r+30,max(0,c-30):c+30].std()); rms=float(np.sqrt((d[yy[k],xx[k]]**2).mean())); vis=rms/(6.+.6*gs); pos=(f>.30)|(f>=max(.12,.92*f.max())); near=cv2.dilate((f>0).astype(np.uint8),np.ones((3,3),np.uint8))>0; lab[near&(lab==0)]=255; lab[pos]=i+1 if vis>VIS else 255; info.append((t["kind"],t["clothing"],round(vis,2)))
    return new,lab,info
def styles(fl,rng):
    if PN is not None and rng.random()<.85: return Style2(PN,fl,rng)
    return styles0(fl,rng)
def styles0(fl,rng):
    """style of the flight with random spread; the measured styles of the other painter are taken when they exist"""
    return Style(sharp=(float(np.exp(rng.normal(-1.0,.6))),float(rng.uniform(.9,1.9))),sig=np.array([.52,.52,.60])*float(np.exp(rng.normal(.10,.18))),nsd=((0,.15,.3,.6,1.),np.array([.006,.007,.012,.013,.008])*float(np.exp(rng.normal(0,.4)))))
def one(G,lib,rng,npos=None):
    w,fl,E,N,src,sp,ppl=G.get(); img,z=fill(np.ascontiguousarray(w)); az,el=sunat(fl,E,N); u=rng.random(); npos=(0 if u<.10 else int(rng.integers(3,10))) if npos is None else npos; nh=int(rng.integers(0,6)); npos,nh=(min(npos,4),min(nh,2)) if ppl else (npos,nh)
    if PN is not None and not ppl and src!=3 and rng.random()<OTHER: x,lab,info=paint_other(img,fl,E,N,rng,min(npos,6),min(nh,3))
    else: st=styles(fl,rng); F=img.astype(np.float32); lab,info=paint_mine(F,rng,lib,az,el,st,npos,nh,avoid=ppl if ppl else sp if src==3 else [sp] if sp else ()); x=np.clip(np.round(F),0,255).astype(np.uint8)
    if z.any(): lz=cv2.resize(z.astype(np.uint8),(64,64),interpolation=cv2.INTER_AREA); lz=cv2.dilate((cv2.resize(z.astype(np.float32),(64,64),interpolation=cv2.INTER_AREA)>0).astype(np.uint8),np.ones((5,5),np.uint8))>0; lab[lz]=255
    if src==3: lab[31:33]=255; lab[:,31:33]=255                                     # joints between the four pieces do not count
    if ppl:                                                                         # a real person counts like a painted thing; ground further than 3 m away does not count (there may be more people)
        yy,xx=np.mgrid[0:64,0:64]*4+1.5; D=np.stack([np.hypot(yy-a,xx-b) for a,b in ppl]); d=D.min(0); k=D.argmin(0); far=(d>30)&(lab==0); lab[far]=255; lab[(d<=9)]=255; m=(d<=3.6)|((D<=D.reshape(len(ppl),-1).min(1)[:,None,None]+.01).any(0)); lab[m]=(k[m]+200).astype(np.uint8); info=info+[("real","",9.)]*len(ppl)
    if src!=3 and rng.random()<.25: x,lab=geo(x,lab,rng)
    x=photo(x,rng); k=int(rng.integers(8)); x=np.rot90(x[:,::-1] if k&4 else x,k&3); lab=np.rot90(lab[:,::-1] if k&4 else lab,k&3); x=np.ascontiguousarray(x); return x,(level4(x) if src==3 else level(x)),lab,info,src,sp is not None
if __name__=="__main__":
    lim=float(sys.argv[1]); opt=dict(a.split("=") for a in sys.argv[2:]); rng=np.random.default_rng(int(opt.get("seed",time.time()))); new=opt.get("new","0")=="1"; R=open_ring("w+" if new else "r+"); lib=Lib(); G=Ground(rng,float(opt.get("hard",0)),real=float(opt.get("real",.12))); G.fly=float(opt.get("fly",0)); G.win=float(opt.get("win",.45)); t0=time.time(); n=0; tl=time.time(); lim_ahead=int(opt.get("ahead",10**9))
    while time.time()-t0<lim and not os.path.exists(ME+"/stop_feed"):
        if R["pos"][0]-R["pos"][1]>NR*float(opt.get("lead",.75)): time.sleep(.3); continue          # far enough ahead of the training
        try: x,m,y,info,src,h=one(G,lib,rng)
        except Exception as e: print("ERR",repr(e)[:200],flush=True); G.q=G.q[:-1]; continue
        p=int(R["pos"][0]); i=p%NR; R["x"][i]=x; R["m"][i]=m; R["y"][i]=y; R["info"][i]=(src,h,len(info),0,0,0,0,time.time()-t0); R["pos"][0]=p+1; n+=1
        if n%500==0: print(n,round(time.time()-t0),"s",round(500/(time.time()-tl),1),"windows/s; people",sum(map(len,G.R.values())),"library",sum(len(v) for v in lib.by.values()),"cells",len(G.X),"windows",len(G.D),"hard",sum(map(len,G.H.values())),"new cells",len(G.PC),flush=True); tl=time.time(); lib.load()
    print("END",n)
