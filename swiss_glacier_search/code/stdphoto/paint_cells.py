"""paint_cells.py NET.pt [n=130] [per=2] [skip=0 step=1] [tag=] [seconds=]: the search situation. Remains (3 in each of `per` 64 m windows, kinds and clothing evenly shared) are painted into the raw 10 cm picture of whole test cells (never on a glacier flight, newest photo) before the network sees it; then the whole cell is searched exactly like stdsweep.py (most 64 places, crowd rule) -> out/pc_TAG.csv (one line per thing: s = number, s0 = number at the same place of the untouched picture)"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,time,zlib; O="/data/glacier_work/search/stdphoto"; sys.path.insert(0,O); from cells25 import *; from style25 import style25,fid,PN; from measure25 import nearmask
net=sys.argv[1]; opt=dict(a.split("=") for a in sys.argv[2:]); tag=opt.get("tag",os.path.basename(net)[:-3]); per=int(opt.get("per",2)); cache.use(O+"/store_test.db"); fastread.pool(3); T=pd.read_csv(O+"/list_test.csv"); T=T[T.part=="new"].iloc[int(opt.get("skip",0))::int(opt.get("step",1))][:int(opt.get("n",130))]; f=f"{O}/out/pc_{tag}.csv"; done=set()
if os.path.exists(f): q=pd.read_csv(f); done=set(zip(q.E,q.N))
F=open_net(net); PAIR=[(k,c) for k in PN.REMAINS for c in PN.CLOTHES]; t0=time.time(); lim=float(opt.get("seconds",3000)); nn=0
for r in T.itertuples():
    if (r.E,r.N) in done: continue
    if time.time()-t0>lim: print("time limit"); break
    img,v,_=cell(int(r.E),int(r.N),"a",int(r.year)); rng=np.random.default_rng(zlib.crc32(f"pc_{r.E}_{r.N}".encode())); L=[PAIR[i] for i in rng.permutation(28)]; new=img.copy(); lab=np.zeros(img.shape[:2],np.int32); R=[]; used=[]
    for k in range(per):
        for _ in range(40):
            y,x=rng.integers(60,2060-640,2)
            if all(abs(y-a)>=640 or abs(x-b)>=640 for a,b in used) and on(r.E-6+(x+320)*.1,r.N+206-(y+320)*.1) and v[y:y+640,x:x+640].mean()>.98: break
        else: continue
        used.append((y,x)); fl=fid(int(r.year),rng); w,th,lb=PN.paint_window(np.ascontiguousarray(img[y:y+640,x:x+640]),dict(flight=fl,E0=r.E-6+x*.1,N1=r.N+206-y*.1,res=.1),rng,3,0,year_style=style25(int(r.year),rng),kinds=L[3*k:3*k+3]); new[y:y+640,x:x+640]=w; yy,xx=np.nonzero(lb==1); tr=[t for t in th if t["what"]=="remains"]
        if not tr or not len(yy): continue
        o_=np.argmin([(yy-t["row"])**2+(xx-t["col"])**2 for t in tr],0)
        for j,t in enumerate(tr): R.append(t); t["row"]+=int(y); t["col"]+=int(x); lab[yy[o_==j]+y,xx[o_==j]+x]=len(R)
    if not R: open(f+".empty","a").write(f"{r.E},{r.N}\n"); continue
    P=F.find(new,v); P0=F.find(img,v); g=[]
    for j,t in enumerate(R):
        m=lab==j+1; s,s1=nearmask(P,m); s0,_=nearmask(P0,m); E,N=r.E-6+t["col"]*.1,r.N+206-t["row"]*.1; g.append(dict(E=r.E,N=r.N,year=r.year,x=round(E,1),y=round(N,1),on=int(on(E,N)),kind=t["kind"],clothing=t["clothing"],light=t["light"],cover=t["cover"],area=t["area"],contrast=t["contrast"],colour=t["colour"],s=round(s,3),s1=round(s1,3),s0=round(s0,3)))
    pd.DataFrame(g).to_csv(f,mode="a",header=not os.path.exists(f),index=False); nn+=1
    if nn%20==0: print(nn,"cells",round(time.time()-t0),"s",flush=True)
q=pd.read_csv(f); print(len(q),"things in",q.groupby(["E","N"]).ngroups,"cells"); 
for z in (1.,.7,.4,.1,-.2): print("limit",z,round(float(((q.s>=z)&(q.s0<z)).mean()),3))
