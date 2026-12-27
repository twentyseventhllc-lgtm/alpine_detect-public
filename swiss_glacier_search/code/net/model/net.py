"""net.py: the network. Input 4 bands at 10 cm: R,G,B divided by the local brightness (median over about 20 m) and the logarithm of that brightness; output one number (logit) every 40 cm."""
import torch, torch.nn as nn, torch.nn.functional as F
class CB(nn.Sequential):
    def __init__(s,a,b,k=3,st=1): super().__init__(nn.Conv2d(a,b,k,st,k//2,bias=False),nn.BatchNorm2d(b),nn.ReLU(inplace=True))
class Res(nn.Module):
    def __init__(s,c): super().__init__(); s.a=CB(c,c); s.b=nn.Conv2d(c,c,3,1,1,bias=False); s.n=nn.BatchNorm2d(c)
    def forward(s,x): return F.relu(x+s.n(s.b(s.a(x))),inplace=True)
class Net(nn.Module):
    """w = widths at 20, 40, 80 cm; d = number of residual blocks at 20 cm, 40 cm, 80 cm, 40 cm again"""
    def __init__(s,inp=4,w=(32,64,128),d=(1,2,2,1),out=1):
        super().__init__(); s.cfg=dict(inp=inp,w=tuple(w),d=tuple(d),out=out); a,b,c=w
        s.stem=CB(inp*4,a); s.b1=nn.Sequential(*[Res(a) for _ in range(d[0])]); s.d1=CB(a,b,3,2); s.b2=nn.Sequential(*[Res(b) for _ in range(d[1])]); s.d2=CB(b,c,3,2); s.b3=nn.Sequential(*[Res(c) for _ in range(d[2])]); s.up=CB(c,b,1); s.b4=nn.Sequential(*[Res(b) for _ in range(d[3])]); s.head=nn.Sequential(CB(b,b,3),nn.Conv2d(b,out,1))
        nn.init.constant_(s.head[-1].bias,-4.6); nn.init.normal_(s.head[-1].weight,std=.01)
    def features(s,x): x=F.pixel_unshuffle(x,2); x=s.b1(s.stem(x)); y=s.b2(s.d1(x)); z=s.b3(s.d2(y)); z=F.interpolate(s.up(z),size=y.shape[-2:],mode="nearest"); return s.b4(y+z)
    def last(s,h): return s.head(h)
    def forward(s,x): return s.last(s.features(x))
class NetG(nn.Module):
    """the larger network of the second look, grown out of the small one: its layers with their weights (t), a branch with the full detail at 10 and 20 cm (f0, f1, fr, fz) and further residual blocks at 40 and 80 cm. The new parts start neutral: at the beginning it gives the same numbers as the small one"""
    def __init__(s,cfg1,fine=(24,48),nf=2,add=(2,1)):
        super().__init__(); s.cfg=dict(cfg1=cfg1,fine=tuple(fine),nf=nf,add=tuple(add)); s.t=Net(**cfg1); a,b,c=cfg1["w"]; i=cfg1["inp"]; p,q=fine; s.f0=CB(i,p); s.f1=CB(p,q,3,2); s.fr=nn.Sequential(*[Res(q) for _ in range(nf)]); s.fz=nn.Conv2d(q,b,3,2,1); nn.init.zeros_(s.fz.weight); nn.init.zeros_(s.fz.bias); s.r2=nn.Sequential(*[Res(b) for _ in range(add[0])]); s.r3=nn.Sequential(*[Res(c) for _ in range(add[1])])
        for k in (*s.r2,*s.r3): nn.init.zeros_(k.n.weight)
    def features(s,x):
        t=s.t; y=F.relu(t.d1(t.b1(t.stem(F.pixel_unshuffle(x,2))))+s.fz(s.fr(s.f1(s.f0(x))))); y=s.r2(t.b2(y)); z=s.r3(t.b3(t.d2(y))); z=F.interpolate(t.up(z),size=y.shape[-2:],mode="nearest"); return t.b4(y+z)
    def last(s,h): return s.t.head(h)
    def forward(s,x): return s.last(s.features(x))
def build(cfg):
    if cfg.get("kind")=="E": from eff import NetE; return NetE(**{k:v for k,v in cfg.items() if k!="kind"})
    return NetG(**cfg) if "cfg1" in cfg else Net(**cfg)
def fuse(m):
    """joins convolution and normalisation for the search (same result, faster)"""
    import copy; m=copy.deepcopy(m).eval()
    def go(q):
        for n,c in q.named_children():
            if isinstance(c,CB): setattr(q,n,nn.Sequential(nn.utils.fusion.fuse_conv_bn_eval(c[0],c[1]),nn.ReLU(inplace=True)))
            elif isinstance(c,Res): c.a=nn.Sequential(nn.utils.fusion.fuse_conv_bn_eval(c.a[0],c.a[1]),nn.ReLU(inplace=True)); c.b=nn.utils.fusion.fuse_conv_bn_eval(c.b,c.n); c.n=nn.Identity()
            else: go(c)
    go(m); return m
def macs(m,h,w):
    n=[0]; H=[]
    for q in m.modules():
        if isinstance(q,nn.Conv2d): H.append(q.register_forward_hook(lambda q,i,o: n.__setitem__(0,n[0]+o.shape[-1]*o.shape[-2]*q.weight.numel())))
    with torch.no_grad(): m(torch.zeros(1,m.cfg.get("inp",4),h,w))
    for h_ in H: h_.remove()
    return n[0]
