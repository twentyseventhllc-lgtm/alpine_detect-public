"""look2.py: search in two looks. The small network (net.py, Net) looks at the whole picture; around each of its strongest places the large network (NetG, the small one with further layers and full 10 cm detail, trained on) looks again at 9.6 x 9.6 m in up to 8 positions (turned, mirrored); its mean answer counts.
A place in a crowd of similar places (more than 2 others of the first look within 20 m, as in rubble with coloured stones) loses .4*log(1+n-2); up to 2 neighbours cost nothing, so that several pieces of one find are not punished.
  join(SMALL.pt,LARGE.pt,OUT.pt,lim1,lim2) : one file with both networks
  F=open_net(FILE); F.find(img,valid) -> list (row, col, number, number of the first look), strongest first. Places below lim1 at the first look get a number below -20"""
from infer import *
SZ=96
class Finder2(Finder):
    def __init__(s,f):
        c=torch.load(f,weights_only=False,map_location="cpu"); s.info={k:c.get(k) for k in("step","date","args","made")}; two=("ema2" in c)
        def ready(cfg,st): m=build(cfg); m.load_state_dict(st); return fuse(m).to(dtype=torch.bfloat16,memory_format=torch.channels_last).eval()
        s.net=ready(c["cfg1"],c["ema1"]) if two else ready(c["cfg"],c["ema"]); s.net2=ready(c["cfg2"],c["ema2"]) if two else s.net; s.lim1=float(c.get("lim1",-1.)); s.lim2=float(c.get("lim2",-1.)); s.mix=float(c.get("mix",0.)); s.crowd=tuple(c.get("crowd",(.4,2.))); g=np.random.default_rng(0); a,d=g.uniform(0,2*np.pi,300),200*np.sqrt(g.uniform(0,1,300)); s.DY,s.DX=(d*np.sin(a)).astype(int),(d*np.cos(a)).astype(int)
    def cut(s,ij):
        """crops of the prepared picture, the 40 cm place (i,j) in the middle: rows i*4-48 .. i*4+48"""
        X=s.X; h=SZ//2; H,W=X.shape[1:]; O=np.empty((len(ij),4,SZ,SZ),np.float32)
        for k,(i,j) in enumerate(ij):
            r0,r1,c0,c1=i*4-h,i*4+h,j*4-h,j*4+h; O[k]=X[:,r0:r1,c0:c1] if r0>=0 and c0>=0 and r1<=H and c1<=W else np.pad(X[:,max(0,r0):r1,max(0,c0):c1],((0,0),(max(0,-r0),max(0,r1-H)),(max(0,-c0),max(0,c1-W))),mode="reflect")
        return O
    def score(s,Y,turns,net=None):
        """mean over the positions of the strongest answer within 1 m of the middle"""
        x=torch.from_numpy(Y); R=0.; m=SZ//8; net=net or s.net2
        with torch.inference_mode():
            for k in turns:
                a=x.flip(3) if k&4 else x; a=torch.rot90(a,k&3,(2,3)); y=net(a.to(torch.bfloat16).contiguous(memory_format=torch.channels_last)).float()[:,0]; y=torch.rot90(y,-(k&3),(1,2)); y=y.flip(2) if k&4 else y; R=R+y[:,m-2:m+3,m-2:m+3].amax((1,2)).numpy()
        return R/len(turns)
    def crowded(s,Q,A,v):
        """number of other first-look places A within 20 m of each place Q, for a full circle of seen ground"""
        A=np.array([p[:2] for p in A],float).reshape(-1,2); O=np.zeros(len(Q))
        for i,q in enumerate(Q):
            d=np.hypot(A[:,0]-q[0],A[:,1]-q[1]); n=((d<200)&(d>20)).sum()
            if n: y,x=int(q[0])+s.DY,int(q[1])+s.DX; k=(y>=0)&(x>=0)&(y<v.shape[0])&(x<v.shape[1]); O[i]=n/max(v[y[k],x[k]].sum()/300.,.1)
        return O
    def second(s,P,most=64,A=None,v=None):
        """P = places of the first look (row, col, number), strongest first: all above lim1 (at most `most`) in 2 positions, those above lim2 in 6 more. Fixed limits, so that tests on small windows follow the same rule as the search"""
        Q=[p for p in P if p[2]>=s.lim1][:most]; R=[(p[0],p[1],p[2]-30.,p[2]) for p in P[len(Q):]]
        s.raw={}
        if not Q: return R
        Y=s.cut([(int(r)//4,int(c)//4) for r,c,_ in Q]); z=np.concatenate([s.score(Y[i:i+32],(0,5)) for i in range(0,len(Q),32)]); o=np.flatnonzero(z>=s.lim2); f=z.copy()
        if len(o): q=np.concatenate([s.score(Y[o[i:i+32]],(1,2,3,4,6,7)) for i in range(0,len(o),32)]); f[o]=(z[o]*2+q*6)/8
        if s.mix: f=(1-s.mix)*f+s.mix*np.array([p[2] for p in Q])
        g_=f; n_=s.crowded(Q,A,v) if A is not None else np.zeros(len(Q))
        if A is not None and s.crowd[0]: f=f-s.crowd[0]*np.log1p(np.maximum(n_-s.crowd[1],0))
        s.raw={(p[0],p[1]):(round(float(a),3),round(float(b),1)) for p,a,b in zip(Q,g_,n_)}          # number before the crowd rule and number of neighbours, only for tests
        return sorted([(p[0],p[1],float(v),p[2]) for p,v in zip(Q,f)]+R,key=lambda t:-t[2])
    def find(s,img,valid,lo=-6.,keep=None,most=64,ok=None):
        """keep = mask in pixels: only places on it are taken (for tests with painted things; painted things do not count as neighbours)"""
        P=peaks(s.heat(img,valid),max(lo,s.lim1) if keep is None else lo,most=1500 if keep is None else 4000); A=P
        if ok is not None: P=[p for p in P if ok(p[0],p[1])]                       # only places inside the cell and on ice + 60 m get the second look
        if keep is not None: k=cv2.dilate(keep.astype(np.uint8),np.ones((21,21),np.uint8))>0; on=[bool(k[min(int(p[0]),k.shape[0]-1),min(int(p[1]),k.shape[1]-1)]) for p in P]; A=[p for p,o in zip(P,on) if not o and p[2]>=s.lim1]; P=[p for p,o in zip(P,on) if o]
        return s.second(P,4000 if keep is not None else most,A,valid)
def open_net(f): return Finder2(f)
def join(small,large,out,lim1,lim2,mix=0.,crowd=(.4,2.)):
    import time; a,b=[torch.load(x,weights_only=False) for x in(small,large)]; torch.save(dict(cfg1=a.get("cfg1",a.get("cfg")),ema1=a.get("ema1",a.get("ema")),cfg2=b["cfg"],ema2=b["ema"],lim1=lim1,lim2=lim2,mix=mix,crowd=crowd,step=b["step"],args=b["args"],date=b["date"],made=time.strftime("%Y-%m-%d %H:%M")+f" from {os.path.basename(small)} and {os.path.basename(large)}"),out)
if __name__=="__main__": join(*sys.argv[1:4],*map(float,sys.argv[4:]))
