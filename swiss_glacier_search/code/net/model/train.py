"""train.py NAME SECONDS [key=value ...]: trains the network on the rotating store of feed.py.
keys: w=32,96,160 d=0,1,2,0 lr=.002 bs=32 wn=1 (weight of the ground) gp=1 (focus on badly found things) easy=1 (things that look like nothing count less) from=FILE.pt (go on from these weights) steps=N (planned number of steps for the falling learning rate) threads=1 world=2 (two processes with one thread each; every avg=8 steps they take the mean of their weights) warm=200
Loss: every place without remains counts as negative with the focal loss (only the mistaken ones count much), every painted thing counts once: its best place (soft maximum over its places) has to be high, and a small share for all its places.
Writes w/NAME.pt (mean of the last weights, that is what the search uses) every 2 minutes and w/NAME.log"""
import os,sys,time; opt=dict(a.split("=",1) for a in sys.argv[3:]); TH=int(opt.get("threads",1)); WORLD=int(opt.get("world",2)); RANK=int(os.environ.get("RANK_",0)); os.environ["OMP_NUM_THREADS"]=str(TH); os.environ.setdefault("OMP_WAIT_POLICY","PASSIVE"); ME=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,ME)
import numpy as np, torch, torch.nn.functional as F, copy, subprocess; from net import *; torch.set_num_threads(TH); import torch.distributed as DD
def inputs(x,m):
    """x uint8 (B,H,W,3), m logarithm of the local brightness (B,H/16,W/16) -> network input (B,4,H,W)"""
    a=torch.log(x.float()+6.).permute(0,3,1,2); M=F.interpolate(m[:,None].float(),scale_factor=16,mode="bilinear",align_corners=False); return torch.cat([(a-M)*1.25,(M-4.6)*1.5],1).to(memory_format=torch.channels_last)
def loss_fn(z,y,gam=2.,gp=1.,dense=.25,wn=1.,easy=0.):
    """z (B,64,64) numbers of the network, y labels"""
    z=z.float(); neg=(y==0); ln=F.softplus(z); pn=torch.sigmoid(z); L0=(ln*pn**gam)[neg].sum(); B=z.shape[0]; key=(torch.arange(B)[:,None,None]*256+y.long()); pos=(y>0)&(y<255); 
    if not pos.any(): return wn*L0,L0,z.sum()*0,0,None
    k=key[pos]; u,ix=torch.unique(k,return_inverse=True); zp=z[pos]; n=len(u); be=2.; mx=torch.full((n,),-1e4).scatter_reduce(0,ix,zp.detach(),"amax"); s=torch.zeros(n).index_add(0,ix,torch.exp(be*(zp-mx[ix]))); c=torch.zeros(n).index_add(0,ix,torch.ones_like(zp)); o=mx+torch.log(s/c**.5)/be      # between the mean and the maximum
    p=torch.sigmoid(o); h=torch.clamp(torch.sigmoid(o.detach()+2.5),.25,1.) if easy else 1.; L1=(h*F.softplus(-o)*(1-p)**gp).sum(); pd=torch.sigmoid(zp); L2=((F.softplus(-zp)*(1-pd)**gam)/c[ix]).sum(); return wn*L0+L1+dense*L2,L0,L1,n,mx
if __name__=="__main__":
    name,lim=sys.argv[1],float(sys.argv[2]); bs=int(opt.get("bs",32)); lr=float(opt.get("lr",.002)); steps=int(opt.get("steps",3000)); warm=int(opt.get("warm",200)); torch.manual_seed(int(opt.get("seed",0))); rng=np.random.default_rng((int(opt.get("seed",0))+7)*10+RANK); bs//=WORLD; kid=None
    if WORLD>1:
        rdv=f"{ME}/tmp/rdv_{name}"
        if RANK==0:
            if os.path.exists(rdv): os.remove(rdv)
            kid=[subprocess.Popen([sys.executable,"-u","-W","ignore",os.path.abspath(__file__)]+sys.argv[1:],env=dict(os.environ,RANK_=str(r))) for r in range(1,WORLD)]
        DD.init_process_group("gloo",init_method="file://"+rdv,rank=RANK,world_size=WORLD)
    if "from" in opt:
        c=torch.load(opt["from"],weights_only=False); m=build(c["cfg"]); m.load_state_dict(c["ema"])
        if opt.get("grow","0")=="1": g=NetG(c["cfg"]); g.t.load_state_dict(c["ema"]); m=g                        # goes on as the larger network
    else: m=Net(w=tuple(map(int,opt.get("w","32,96,160").split(","))),d=tuple(map(int,opt.get("d","0,1,2,0").split(","))))
    m=m.to(memory_format=torch.channels_last).train(); ema=copy.deepcopy(m).eval(); dec=[p for p in m.parameters() if p.ndim>1]; nod=[p for p in m.parameters() if p.ndim<=1]; o=torch.optim.AdamW([dict(params=dec,weight_decay=.02),dict(params=nod,weight_decay=0.)],lr=lr,betas=(.9,.99)); R={k:np.load(f"{ME}/ring/{k}.npy",mmap_mode="r") for k in("x","m","y","info","pos")}; NR=len(R["x"]); log=open(f"{ME}/w/{name}.log","a"); t0=time.time(); ts=t0; H=[]; N=sum(p.numel() for p in m.parameters())
    def say(*a):
        if RANK: return
        s=" ".join(map(str,a)); print(s,flush=True); log.write(s+"\n"); log.flush()
    say(time.strftime("%H:%M:%S"),name,sys.argv[1:],f"{N/1e6:.2f} M numbers"); used0=int(R["pos"][0]); step=0; seen=0; PW=np.load(f"{ME}/ring/pos.npy",mmap_mode="r+"); PW[1]=PW[0]-NR//4 if RANK==0 else PW[1]
    def save():
        if RANK: return
        torch.save(dict(cfg=m.cfg,ema=ema.state_dict(),net=m.state_dict(),step=step,args=sys.argv[1:],date=time.strftime("%Y-%m-%d %H:%M:%S")),f"{ME}/w/{name}.tmp"); os.replace(f"{ME}/w/{name}.tmp",f"{ME}/w/{name}.pt")
    flag=torch.zeros(1); AVG=int(opt.get("avg",8))
    while step<steps:
        if WORLD>1:
            if step%AVG==0 and step:                                    # the processes work on their own and take the mean of their weights every AVG steps
                with torch.no_grad():
                    ts_=[v for v in m.state_dict().values() if v.dtype.is_floating_point]; g=torch.cat([v.reshape(-1).float() for v in ts_]); DD.all_reduce(g); g/=WORLD; i0=0
                    for v in ts_: v.copy_(g[i0:i0+v.numel()].view_as(v)); i0+=v.numel()
                flag[0]=float(time.time()-t0>=lim or os.path.exists(f"{ME}/stop_{name}")); DD.all_reduce(flag)
                if flag[0]>0: break
        elif time.time()-t0>=lim: break
        have=min(int(R["pos"][0]),NR)
        if have<bs*4: time.sleep(2); continue
        I=np.sort(rng.choice(have,bs,replace=False)); x=torch.from_numpy(R["x"][I]); mm=torch.from_numpy(R["m"][I]); y=torch.from_numpy(R["y"][I]); k=int(rng.integers(8)); step+=1; f=step/warm if step<warm else .5*(1+np.cos(np.pi*min(1.,max((step-warm)/max(1,steps-warm),(time.time()-t0)/lim))))*.985+.015
        for g in o.param_groups: g["lr"]=lr*f
        X=inputs(x,mm)
        if k&4: X=X.flip(3); y=y.flip(2)
        if k&3: X=torch.rot90(X,k&3,(2,3)); y=torch.rot90(y,k&3,(1,2))
        X=X.contiguous(memory_format=torch.channels_last); X[:,:3]+=torch.randn(X.shape[0],3,1,1)*.05+torch.randn(X.shape[0],1,1,1)*.08
        CH=int(opt.get("chunk",bs)); nrm=max(int(sum(len(torch.unique(q[(q>0)&(q<255)])) for q in y)),8*bs//16); Z=[]; L0=L1=0.; n=0; MX=[]          # in pieces, to keep the memory small
        for q in range(0,bs,CH):
            with torch.autocast("cpu",dtype=torch.bfloat16): z=m(X[q:q+CH])[:,0]
            L,l0,l1,k_,mx=loss_fn(z,y[q:q+CH],gp=float(opt.get('gp',1)),wn=float(opt.get('wn',1)),easy=float(opt.get('easy',0))); (L/nrm).backward(); Z.append(z.detach().float()); L0+=float(l0); L1+=float(l1); n+=k_; MX+=[mx.numpy()] if mx is not None else []
        z=torch.cat(Z); mx=np.concatenate(MX) if MX else None
        gn=float(torch.nn.utils.clip_grad_norm_(m.parameters(),5.)); o.step(); o.zero_grad(set_to_none=True); seen+=bs
        if RANK==0: PW[1]+=int(bs*WORLD*float(opt.get("fresh",.7)))                    # tells the feeding process how much was used (fresh = new windows per used window)
        with torch.no_grad():
            d=min(.998,(1+step)/(20+step))
            for a,b in zip(ema.state_dict().values(),m.state_dict().values()):
                if a.dtype.is_floating_point: a.mul_(d).add_(b,alpha=1-d)
                else: a.copy_(b)
        zz=z.detach().float(); neg=zz[y==0]; H.append((float(L0)/max(n,1),float(L1)/max(n,1),n,neg.topk(20).values.numpy(),mx if mx is not None else np.zeros(0),gn,neg.numel()))
        if step%int(opt.get('show',100))==0:
            nt=np.sort(np.concatenate([h[3] for h in H]))[::-1]; km=sum(h[6] for h in H)*.16/1e6; q=np.concatenate([h[4] for h in H]); th=[float(nt[min(len(nt)-1,int(r*km))]) for r in (50,500)]; say(time.strftime("%H:%M:%S"),step,f"loss neg {np.mean([h[0] for h in H]):.3f} pos {np.mean([h[1] for h in H]):.3f}; things found at 50 and 500 false places per km2: {np.mean(q>th[0])*100:.0f} {np.mean(q>th[1])*100:.0f} % (limits {th[0]:.1f} {th[1]:.1f}); gradient {np.median([h[5] for h in H]):.1f}; {len(H)*bs*WORLD/(time.time()-ts):.0f} windows/s; fed {(int(R['pos'][0])-used0)/seen/WORLD:.2f} new per used"); H=[]; ts=time.time()
        if step%int(opt.get('save',300))==0: save()
    save(); say("END",step,"steps",round(time.time()-t0),"s")
