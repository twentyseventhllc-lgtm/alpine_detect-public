"""measure25.py NET.pt MODE [set=test25] [every=1] [part=0 parts=1] [tag=]: number of the network at every painted thing (and at the same place of the untouched picture).
MODE a = 10 cm pixels as delivered; b = the 20 cm overview (cubic reduction, JPEG 95 with halved colour), enlarged to 10 cm again before the network sees it
-> out/w_TAG_MODE_SET.csv"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,time; O="/data/glacier_work/search/stdphoto"; S="/data/glacier_work"; sys.path[:0]=[O,S+"/search/net/model"]; sys.dont_write_bytecode=True
from look2 import *; from style25 import half; import pandas as pd; os.makedirs(O+"/out",exist_ok=True)
def up(a): return cv2.resize(a,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC)
def view(a,mode):
    if mode=="a": return np.ascontiguousarray(a)
    return np.ascontiguousarray(up(half(a)))
def nearmask(P,m,r=5,raw=None):
    """strongest place on the mask: number, first look; with raw also the number before the crowd rule and the neighbours"""
    if not m.any(): return (-99.,-99.) if raw is None else (-99.,-99.,-99.,0.)
    k=cv2.dilate(m.astype(np.uint8),np.ones((2*r+1,)*2,np.uint8))>0; q=[(z,z1,*(() if raw is None else raw.get((a,b),(-99.,0.)))) for a,b,z,z1 in P if k[min(int(a),k.shape[0]-1),min(int(b),k.shape[1]-1)]]; return max(q,default=(-99.,-99.) if raw is None else (-99.,-99.,-99.,0.))
def windows(F,mode,sname,opt,out):
    T=pd.read_csv(f"{O}/{sname}.csv"); ids=T.id.unique()[::int(opt.get("every",1))][int(opt.get("part",0))::int(opt.get("parts",1))]; T=T[T.id.isin(set(ids))].reset_index(drop=True); R=[]; t0=time.time(); org="win" if sname=="test25" else sname+"_org"
    for w,g in T.groupby("id",sort=False):
        a=cv2.imread(f"{O}/{sname}/{w}.png")[...,::-1]; b=cv2.imread(f"{O}/{org}/{w}.png")[...,::-1]; lb=cv2.imread(f"{O}/{sname}/{w}_label.png",-1); v=b.max(2)>0; v=None if v.mean()>.999 else cv2.morphologyEx(cv2.erode(v.astype(np.uint8),np.ones((3,3),np.uint8)),cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))>0; vv=np.ones(a.shape[:2],bool) if v is None else v; P=F.find(view(a,mode),vv,-6.,lb>0); raw=dict(F.raw); P0=F.find(view(b,mode),vv,-6.,lb>0)
        for what,lab in (("remains",1),("harmless",2)):
            q=g[g.what==what]
            if not len(q): continue
            yy,xx=np.nonzero(lb==lab); o_=np.argmin([(yy-r.row)**2+(xx-r.col)**2 for r in q.itertuples()],0) if len(yy) else np.zeros(0,int)
            for j,(i,r) in enumerate(zip(q.index,q.itertuples())): m=np.zeros(lb.shape,bool); m[yy[o_==j],xx[o_==j]]=True; R.append((i,*nearmask(P,m,raw=raw),nearmask(P0,m)[0]))
    T=T.join(pd.DataFrame(R,columns=["i","s","s1","sraw","n20","s0"]).set_index("i")); T.to_csv(out,index=False); print(out,len(ids),"windows",len(R),"things",round(time.time()-t0),"s",flush=True); return T
if __name__=="__main__":
    net,mode=sys.argv[1:3]; opt=dict(a.split("=") for a in sys.argv[3:]); s=opt.get("set","test25"); tag=opt.get("tag",os.path.basename(net)[:-3]); F=open_net(net); T=windows(F,mode,s,opt,f"{O}/out/w_{tag}_{mode}_{s}"+(f"_{opt['part']}" if "part" in opt else "")+".csv"); q=T[T.what=="remains"]
    for z in (.8,.58,.31,.11,-.16,-.37): print("limit",z,"found",round(float(((q.s>=z)&(q.s0<z)).mean()),3),"by kind",{k:round(float(((g.s>=z)&(g.s0<z)).mean()),2) for k,g in q.groupby("kind")})
