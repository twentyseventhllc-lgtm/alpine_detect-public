"""cells25.py NET.pt MODE(a|b) [n=460] [part=new|old|all] [skip=0] [step=1] [tag=] [lo=-3] [seconds=3000]: runs a network over the test cells (list_test.csv, bytes kept in store_test.db, so read exactly like the search) -> out/c_TAG_MODE.csv (E,N,year,part,row,col,x,y,z,z1) and out/c_TAG_MODE.km.csv; goes on after a stop.
a = 10 cm as delivered, b = 20 cm overview of the file enlarged to 10 cm"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,time; O="/data/glacier_work/search/stdphoto"; sys.path.insert(0,O); from std import read; import cache,fastread,pandas as pd; from look2 import *; from bands import MK,gE,gN,on
MOST=200                                                                        # places of a cell that get the second look at most (the same in stdsweep.py)
def maskkm(e,n,valid):
    m=MK[int((gN-n-200)/10):int((gN-n)/10),int((e-gE)/10):int((e-gE)/10)+20]; v=cv2.resize(valid[60:2060,60:2060].astype(np.float32),(20,20),interpolation=cv2.INTER_AREA); return float((m*v).sum()*1e-4)
def cell(e,n,mode="a",year=None,conns=3):
    a,v,y=read(e-6,n-6,e+206,n+206,1 if mode=="b" else 0,year,conns)
    if mode=="b": a=cv2.resize(a,None,fx=2,fy=2,interpolation=cv2.INTER_CUBIC); v=cv2.resize(v.astype(np.uint8),None,fx=2,fy=2,interpolation=cv2.INTER_NEAREST)>0
    return a,v,y
if __name__=="__main__":
    net,mode=sys.argv[1:3]; opt=dict(a.split("=") for a in sys.argv[3:]); tag=opt.get("tag",os.path.basename(net)[:-3]); cache.use(O+"/store_test.db"); fastread.pool(3); T=pd.read_csv(O+"/list_test.csv"); f=f"{O}/out/c_{tag}_{mode}"; pt=opt.get("part","all"); T=T if pt=="all" else T[T.part==pt]; h=pd.read_csv(O+"/fetched_test.csv"); h=set(zip(h.E,h.N,h.year)); T=T[[(a,b,c) in h for a,b,c in zip(T.E,T.N,T.year)]].iloc[int(opt.get("skip",0))::int(opt.get("step",1))][:int(opt.get("n",460))]; F=open_net(net); lo=float(opt.get("lo",-3)); lim=float(opt.get("seconds",3000)); done=set(); t0=time.time(); n=0
    if os.path.exists(f+".km.csv"): q=pd.read_csv(f+".km.csv"); done=set(zip(q.E,q.N,q.year))
    for r in T.itertuples():
        if (r.E,r.N,r.year) in done: continue
        if time.time()-t0>lim: print("time limit"); break
        img,v,_=cell(int(r.E),int(r.N),mode,int(r.year)); km=maskkm(r.E,r.N,v); A=[]
        for a,b,z,z1 in F.find(img,v,most=MOST,ok=lambda q,w:60<=q<2060 and 60<=w<2060 and on(r.E-6+w*.1,r.N+206-q*.1)):
            if not(60<=a<2060 and 60<=b<2060): continue
            x,y=r.E-6+b*.1,r.N+206-a*.1
            if on(x,y) and z>-20 and z>=lo: A.append((r.E,r.N,r.year,r.part,round(a,1),round(b,1),round(x,1),round(y,1),round(z,3),round(z1,3),*F.raw.get((a,b),(-99.,0.))))
        if A: pd.DataFrame(A,columns="E,N,year,part,row,col,x,y,z,z1,zraw,n20".split(",")).to_csv(f+".csv",mode="a",header=not os.path.exists(f+".csv"),index=False)
        open(f+".km.csv","a").write(("" if done or n else "E,N,year,part,km2\n")+f"{r.E},{r.N},{r.year},{r.part},{km:.5f}\n"); n+=1
        if n%40==0: print(n,"cells",round(time.time()-t0),"s",flush=True)
    K=pd.read_csv(f+".km.csv"); A=pd.read_csv(f+".csv"); z=np.sort(A.z.values)[::-1]; km=K.km2.sum(); print(f,len(K),"cells",round(km,2),"km2; numbers at 1,2,5,10,20,50 per km2:",[round(float(z[min(len(z)-1,max(0,int(round(k*km))-1))]),2) for k in (1,2,5,10,20,50)],round((time.time()-t0)/max(n,1),2),"s per cell")
