"""firstlook.py NET.pt [NET.pt ...]: the first look (small network) alone: places per cell of 200 m above a number (24 test cells) and share of painted remains / real people of the test that get at least this number -> choice of lim1"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; O="/data/glacier_work/search/stdphoto"; sys.path.insert(0,O); from cells25 import *; from measure25 import nearmask
def run(net):
    f=f"{O}/tmp/fl_{os.path.basename(net)}"; c=torch.load(net,weights_only=False)
    if "ema1" in c: torch.save(dict(cfg=c["cfg1"],ema=c["ema1"],step=0,args=[],date=""),f)
    else: torch.save(dict(cfg=c["cfg"],ema=c["ema"],step=0,args=[],date=""),f)
    F=Finder(f); cache.use(O+"/store_test.db"); fastread.pool(3); T=pd.read_csv(O+"/list_test.csv"); T=T[T.part=="new"].iloc[::14][:24]; Z=[]; km=0.; t=0.
    for r in T.itertuples():
        img,v,_=cell(int(r.E),int(r.N),"a",int(r.year)); t0=time.time(); P=peaks(F.heat(img,v),-6.,most=2000); t+=time.time()-t0; km+=maskkm(r.E,r.N,v); Z+=[p[2] for p in P if 60<=p[0]<2060 and 60<=p[1]<2060 and on(r.E-6+p[1]*.1,r.N+206-p[0]*.1)]
    Z=np.sort(np.array(Z))[::-1]; W=pd.read_csv(O+"/test25.csv"); ids=W.id.unique()[::4]; S1=[]
    for w in ids:
        g=W[(W.id==w)&(W.what=="remains")]; a=cv2.imread(f"{O}/test25/{w}.png")[...,::-1]; lb=cv2.imread(f"{O}/test25/{w}_label.png",-1); P=peaks(F.heat(np.ascontiguousarray(a),np.ones(a.shape[:2],bool)),-6.,most=2000); yy,xx=np.nonzero(lb==1)
        if not len(g): continue
        o_=np.argmin([(yy-r.row)**2+(xx-r.col)**2 for r in g.itertuples()],0) if len(yy) else np.zeros(0,int)
        for j in range(len(g)): m=np.zeros(lb.shape,bool); m[yy[o_==j],xx[o_==j]]=True; S1.append(nearmask([(p[0],p[1],p[2],0) for p in P],m)[0])
    S1=np.array(S1); print(os.path.basename(net),f"{len(T)} cells {km:.2f} km2, {t/len(T):.2f} s per cell; {len(S1)} painted remains"); 
    for n in (5,10,15,20,30,40,60): z=Z[min(len(Z)-1,int(n*len(T)))]; print(f"   {n} places per cell ({n*len(T)/km:.0f} per km2): number {z:.2f}, painted remains above it {100*(S1>=z).mean():.0f} %")
if __name__=="__main__":
    for n in sys.argv[1:]: run(n)
