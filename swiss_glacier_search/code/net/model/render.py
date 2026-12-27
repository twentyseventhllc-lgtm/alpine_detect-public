"""render.py: draws things once with the light routine of the painter (paintlib.light) and keeps the result as layers, so that the training can put them on any ground, in any colour, within about a millisecond.
A layer set (10 cm pixels, blur of the photo .50 pixel included): T0 = share of the ground that stays (without the darkening at the foot), T1 = the part of it in the cast shadow, T2 = the same for places in open shade; for every material S = sun part, U = sky part, B = light thrown up by the ground; cov = covered share.
render.py N SEED OUT.pkl SECONDS : N sets, kinds in turn"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,json,time,pickle,math; S="/data/glacier_work"; ME=S+"/search/net/model"; sys.path[:0]=[ME,S+"/search/score/paint"]; sys.dont_write_bytecode=True
import numpy as np,cv2; cv2.setNumThreads(1); import paintlib as PL; from paintlib import NF,NP,G,XX,YY,HALF,make,light,adult,blob,balls,sun
def gf(a,s,**k): return cv2.GaussianBlur(np.asarray(a,np.float32),(0,0),float(s),borderType=cv2.BORDER_REFLECT)
PL.gf=gf                                                                 # same blur, faster
def noise(rng,sig): n=gf(rng.standard_normal((NF,NF),dtype=np.float32),sig/G); return n/n.std()
PL.noise=noise
def stone(rng,round_):
    """one stone (or two or three together): rounded = squashed ball with bumps, angular = cut by planes"""
    H=np.zeros((NF,NF),np.float32); M=np.full((NF,NF),-1,np.int16); n=1 if rng.random()<.7 else int(rng.integers(2,5)); L0=float(np.exp(rng.uniform(math.log(.15),math.log(1.7)))); th=0.
    for i in range(n):
        L=L0*(1 if i==0 else rng.uniform(.3,.8)); W=L*rng.uniform(.45,1.); h=min(L,W)*rng.uniform(.25,.9); cx,cy=(rng.uniform(-.1,.1,2) if i==0 else rng.uniform(-1,1,2)*min(1.6,L0*1.6)); a=rng.uniform(0,math.pi); u=((XX-cx)*math.cos(a)+(YY-cy)*math.sin(a))/(L/2); v=(-(XX-cx)*math.sin(a)+(YY-cy)*math.cos(a))/(W/2)
        if round_: e=rng.uniform(2.,3.2); r=(np.abs(u)**e+np.abs(v)**e)**(1/e)+.07*noise(rng,max(.03,min(L,W)*.25)); z=h*np.sqrt(np.clip(1-r**2,0,None))*(1+.10*noise(rng,max(.03,L*.15)))
        else:
            z=np.full((NF,NF),h,np.float32); k=int(rng.integers(5,10)); A=np.sort(rng.uniform(0,2*math.pi,k))
            for t in A: d=rng.uniform(.75,1.); s_=rng.uniform(.6,3.5); z=np.minimum(z,(d-(u*math.cos(t)+v*math.sin(t)))*s_*h)
            t=rng.uniform(0,2*math.pi); g=rng.uniform(0,.5); z=np.minimum(z,h*(.8+g*(u*math.cos(t)+v*math.sin(t))))*(1+.04*noise(rng,.05))
        up=(z>.01)&(z>H); H[up]=z[up]; M[up]=0
    return H.astype(np.float32),M,f"{n} stones {L0:.2f} m"
def flatpiece(rng):
    """a piece of ground (or a stain, a hole) without height"""
    H=np.zeros((NF,NF),np.float32); M=np.full((NF,NF),-1,np.int16); L=float(np.exp(rng.uniform(math.log(.2),math.log(2.)))); W=L*rng.uniform(.3,1.)
    H,M=blob(rng,0,0,L,W,rng.uniform(0,math.pi),.004,rng.uniform(.1,.5),0,H,M); M=np.where(H>0,0,-1); return np.where(H>0,.004,0).astype(np.float32),M,f"flat {L:.2f} m"
def body(kind,rng):
    """the shapes of the painter, sometimes flattened, with missing limbs or with a rucksack"""
    if kind=="stand": return standing(rng)
    if kind=="bundle" and rng.random()<.4: return garment(rng)
    H,M,t=make(kind,rng)
    if kind in("whole","half"):
        if rng.random()<.45: f=rng.uniform(.25,.8); H=H*f; t+=f", pressed {f:.2f}"
        if rng.random()<.15:
            y,x=np.nonzero(M>=0)
            if len(y): i=rng.integers(len(y)); a=int(NF/2-y[i]),int(x[i]-NF/2); blob(rng,a[1]*G,a[0]*G,rng.uniform(.3,.6),rng.uniform(.2,.4),rng.uniform(0,3),rng.uniform(.1,.25),.2,5,H,M); t+=", with a sack"
    return H,M,t
def strip(H,M,a,b,wa,wb,h,mat,wr):
    """flat strip of cloth from a to b (sleeve, trouser leg, trunk of a jacket)"""
    a,b=np.asarray(a,float),np.asarray(b,float); d=b-a; L=max(np.hypot(*d),1e-3); t=((XX-a[0])*d[0]+(YY-a[1])*d[1])/L**2; s=np.abs(-(XX-a[0])*d[1]+(YY-a[1])*d[0])/L; w=(wa+(wb-wa)*np.clip(t,0,1))/2; ins=(t>-.02)&(t<1.02)&(s<w*(1+.18*wr)); z=h*np.clip(.6+.3*wr,.12,1.2)*np.clip((w-s)/.03,.25,1); u=ins&(z>H); H[u]=z[u]; M[u]=mat
def garment(rng):
    """a jacket or a pair of trousers lying spread out or half folded, sometimes both"""
    H=np.zeros((NF,NF),np.float32); M=np.full((NF,NF),-1,np.int16); D=lambda a:np.array([math.cos(a),math.sin(a)]); wr=noise(rng,rng.uniform(.03,.07)); h=rng.uniform(.02,.10); what=rng.choice(3,p=[.5,.3,.2])
    if what!=1:
        t=rng.uniform(0,6.3); u,w=D(t),D(t+math.pi/2); c=rng.uniform(-.1,.1,2)*(1 if what==0 else 4); l=rng.uniform(.45,.75); b=rng.uniform(.35,.6)*(1 if rng.random()<.6 else .6); strip(H,M,c-u*l/2,c+u*l/2,b,b*rng.uniform(.8,1.1),h,0,wr)
        for q in (-1,1):
            if rng.random()<.8: s0=c+u*l*.42+w*q*b*.4; e=s0+D(t+math.pi+q*rng.uniform(-1.9,.2))*rng.uniform(.22,.32); strip(H,M,s0,e,.16,.14,h,0,wr); strip(H,M,e,e+D(t+math.pi+q*rng.uniform(-2.2,.8))*rng.uniform(.15,.28),.14,.11,h,0,wr)
    if what!=0:
        t=rng.uniform(0,6.3); u,w=D(t),D(t+math.pi/2); c=rng.uniform(-.1,.1,2)*(1 if what==1 else 4); m=1 if what==2 or rng.random()<.5 else 0
        for q in (-1,1): k=c-u*rng.uniform(.3,.45)+w*q*rng.uniform(.06,.16); strip(H,M,c+w*q*.07+u*.12,k,.20,.16,h,m,wr); strip(H,M,k,k+D(t+math.pi+rng.normal(0,.5))*rng.uniform(.2,.42),.16,.12,h,m,wr)
    return H,M,"garment"
def standing(rng):
    """living person, standing, walking or sitting"""
    S=[]; t=rng.uniform(0,6.3); u=np.array([math.cos(t),math.sin(t)]); w=np.array([-u[1],u[0]]); s=rng.uniform(.9,1.07); st=rng.uniform(0,.32); ch=PL.chain
    if rng.random()<.85:
        for q in (-1,1): f=w*q*.09+u*q*st; ch(S,[*(f+u*.10),.05],[*(f-u*.08),.05],.05,.05,3); ch(S,[*f,.08],[*(w*q*.08+u*(q*st*.4+.03)),.46*s],.055,.065,1); ch(S,[*(w*q*.08+u*(q*st*.4+.03)),.46*s],[*(w*q*.07),.88*s],.065,.085,1); sh=w*q*.19; ch(S,[*sh,1.40*s],[*(sh+w*q*.07-u*q*st*.5),1.12*s],.06,.05,0); ch(S,[*(sh+w*q*.07-u*q*st*.5),1.12*s],[*(sh+w*q*.04+u*.12),.92*s],.05,.04,0)
        for q in (-1,0,1): ch(S,[*(w*q*.08),.92*s],[*(w*q*.13),1.40*s],.11,.11,0)
        if rng.random()<.6: ch(S,[*(-u*.20),1.0*s],[*(-u*.20),1.42*s],.14,.13,5)
        ch(S,[*(u*.02),1.52*s],[*(u*.04),1.66*s],.09,.10,2)
    else:
        for q in (-1,1): ch(S,[*(w*q*.1),.15],[*(w*q*.14+u*.42),.40],.085,.065,1); ch(S,[*(w*q*.14+u*.42),.40],[*(w*q*.14+u*.55),.08],.06,.05,1); ch(S,[*(w*q*.14+u*.55),.05],[*(w*q*.14+u*.72),.05],.05,.045,3); ch(S,[*(w*q*.19),.58],[*(w*q*.24+u*.2),.38],.06,.05,0)
        for q in (-1,0,1): ch(S,[*(w*q*.08),.18],[*(w*q*.13),.62],.12,.11,0)
        ch(S,[*(u*.05),.74],[*(u*.07),.84],.09,.10,2)
    H,M=balls(S); return H,M,"standing"
KINDS4=("whole","half","bundle","torn","stand"); HARM=("round","angular","flat")
PN=None
def other(kind,rng):
    """shape of the other painter (paintnet.make_remains): with rucksack, helmet, boots, bones, partly under snow, ground or rubble"""
    global PN
    if PN is None: sys.path.insert(1,S+"/search/net/paint"); import paintnet as PN_; PN=PN_; PN._lib()
    W=np.full((52,52,3),rng.uniform(.25,.8),np.float32)*np.array([1.,1.,.98],np.float32); pal=rng.uniform(.2,.55,(12,1))*np.ones(3); H,M,cols,dq,t=PN.make_remains(rng,NF,kind,"dark",pal,W,None); return np.asarray(H,np.float32),np.asarray(M).astype(np.int16),f"{t['cover']} {t['extras']}"
def down(F,s,ph):
    B=gf(F,s); 
    if ph!=(0,0): B=np.roll(B,ph,(0,1))
    return cv2.resize(B,(NP,NP),interpolation=cv2.INTER_AREA)
def layers(kind,az,el,rng,sig=.50,oth=False):
    for _ in range(8):
        H,M,txt=stone(rng,kind=="round") if kind in("round","angular") else flatpiece(rng) if kind=="flat" else other(kind,rng) if oth and kind!="stand" else body(kind,rng)
        b=M>=0
        if b.sum()>40 and not(b[:12].any() or b[-12:].any() or b[:,:12].any() or b[:,-12:].any()): break
    else: return None
    
    for _ in range(20):
        g=min(abs(rng.normal(0,.22)),.7); t=rng.uniform(0,2*math.pi); pl=(g*math.cos(t),g*math.sin(t)); a_=math.radians(az)
        if math.tan(math.radians(el))-(pl[0]*math.sin(a_)+pl[1]*math.cos(a_))>.25: break
    else: pl=(0.,0.); g=0.
    view=(math.tan(math.radians(rng.uniform(0,27))),rng.uniform(0,2*math.pi)); ph=tuple(int(v) for v in rng.integers(-2,3,2)); k=1. if kind in KINDS4 else 1.4
    wr=(.012*noise(rng,.045)+.006*noise(rng,.02))*k; Q=light(H,M,pl,az,el,None,view,np.where(M>=0,wr,0),rng); alb=np.exp((.10*noise(rng,.07)+.05*noise(rng,.02))*k); s=math.sqrt(max(sig**2-1/12.,1e-4))*5; obj=Q["obj"]; up=(1+Q["nz"])/2*(1-Q["occ"]); dn=(1-Q["nz"])/2; no=(~obj).astype(np.float32); f35=no*(1-.35*Q["occ"])
    A=[down(f35,s,ph),down(f35*(~Q["lit"]),s,ph),down(no*(1-.8*Q["occ"]),s,ph),down(obj*1.,s,ph)]; mats=[int(m) for m in np.unique(Q["mat"][obj])] if obj.any() else []
    for m in mats: q=(Q["mat"]==m)*alb; A+=[down(q*Q["sun"],s,ph),down(q*up,s,ph),down(q*dn,s,ph)]
    A=np.stack(A).astype(np.float32); ch=(np.abs(1-A[0])>.012)|(A[1]>.012)|(np.abs(1-A[2])>.012); ch[:2]=ch[-2:]=False; ch[:,:2]=ch[:,-2:]=False; y,x=np.nonzero(ch)
    if not len(y): return None
    y0,y1,x0,x1=y.min(),y.max()+1,x.min(),x.max()+1; hm=float(H.max()); return dict(kind=kind,az=round(az,1),el=round(el,1),mats=mats,L=A[:,y0:y1,x0:x1].astype(np.float16),off=(int(y0-NP//2),int(x0-NP//2)),txt=txt,area=round(float((M>=0).sum()*G*G),3),height=round(hm,2),slope=round(g,2))
def suns():
    """sun positions of all plain glacier flights 2018 to 2024 (middle of the flight)"""
    K=[k for k in json.load(open(S+"/search/kry_all.json")) if k["rgb"] and k["id"].startswith("kry-") and "2018"<=k["id"][4:8]<="2025"]; from pyproj import Transformer; T=Transformer.from_crs(4326,2056,always_xy=True); R=[]
    for k in K:
        c=np.array(k["geometry"]["coordinates"][0] if k["geometry"]["type"]=="Polygon" else k["geometry"]["coordinates"][0][0]); e,n=T.transform(*c[:,:2].mean(0)); a,h=sun(e,n,k["id"])
        if 15<h<70: R.append((a,h))
    return R
if __name__=="__main__":
    N,seed,out,lim=int(sys.argv[1]),int(sys.argv[2]),sys.argv[3],float(sys.argv[4]); rng=np.random.default_rng(seed); SU=suns(); OTH=len(sys.argv)>5 and sys.argv[5]=="other"; order=("whole","half","bundle","torn","round","whole","half","bundle","torn","angular","flat","stand","half","bundle","torn","round"); L=[]; t0=time.time(); part=0
    for i in range(N):
        if time.time()-t0>lim: break
        a,h=SU[rng.integers(len(SU))]; a=(a+rng.normal(0,6))%360; h=float(np.clip(h+rng.normal(0,3),16,66)); q=layers(order[i%len(order)] if not OTH else ("whole","half","bundle","torn")[i%4],a,h,rng,oth=OTH)
        if q: L.append(q)
        if len(L)>=1000 : pickle.dump(L,open(f"{out}_{part:03d}.tmp","wb"),protocol=5); os.replace(f"{out}_{part:03d}.tmp",f"{out}_{part:03d}.pkl"); print(part,i+1,round(time.time()-t0),"s",flush=True); part+=1; L=[]
    if L: pickle.dump(L,open(f"{out}_{part:03d}.pkl","wb"),protocol=5)
    print("END",i+1,round(time.time()-t0),"s")
