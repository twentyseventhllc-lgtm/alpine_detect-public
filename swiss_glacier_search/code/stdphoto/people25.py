"""people25.py NET.pt [mode=a|b] [tag=] [limits=LIMITS.json] [list=test_people.csv] [name=]: the network on real living people on the real 25 cm photos (people/test_people.csv, marked by eye, found without the network). Whole 200 m cells; a person counts as found when a place lies within 1.5 m of the mark -> out/p_TAG_MODE.csv
s = number as the search gives it (most 64 places a cell, crowd rule: people in a group take numbers from one another); s_alone = number a lone person at this place would get (the other marked people do not count as neighbours; this is how the people test of the 10 cm network was counted); s1 = first look"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,json; O="/data/glacier_work/search/stdphoto"; sys.path.insert(0,O); from cells25 import *; cache.use(O+"/store_people.db"); fastread.pool(3)
if __name__=="__main__":
    net=sys.argv[1]; opt=dict(a.split("=") for a in sys.argv[2:]); mode=opt.get("mode","a"); tag=opt.get("tag",os.path.basename(net)[:-3]); T=pd.read_csv(O+"/people/"+opt.get("list","test_people.csv")); T["cE"]=(T.E//200*200).astype(int); T["cN"]=(T.N//200*200).astype(int); F=open_net(net); R=[]
    for (e,n,y),g in T.groupby(["cE","cN","year"]):
        img,v,yy=cell(int(e),int(n),mode,int(y)); o=T[(T.year==y)&T.E.between(e-6,e+206)&T.N.between(n-6,n+206)]; K=np.zeros(img.shape[:2],np.uint8)
        for r in o.itertuples(): cv2.circle(K,(int((r.E-e+6)*10),int((n+206-r.N)*10)),13,1,-1)
        PP=[F.find(img,v),F.find(img,v,-6.,K>0)]
        for i,r in g.iterrows():
            q=[]
            for P in PP: d=[(z,z1) for a,b,z,z1 in P if np.hypot(e-6+b*.1-r.E,n+206-a*.1-r.N)<=1.5]; q.append(max(d,default=(-99.,-99.)))
            R.append((i,round(q[0][0],3),round(max(q[0][1],q[1][1]),3),round(q[1][0],3),int((np.hypot(o.E-r.E,o.N-r.N)<20).sum()-1)))
    T=T.join(pd.DataFrame(R,columns=["i","s","s1","s_alone","near20"]).set_index("i")); T.to_csv(f"{O}/out/p_{tag}_{mode}{opt.get('name','')}.csv",index=False); L=json.load(open(opt["limits"]))["all"] if "limits" in opt else dict(r1=.8,r2=.58,r5=.31,r10=.11,r20=-.16,r50=-.37); L=[L[k] for k in("r1","r2","r5","r10","r20","r50")]
    f=lambda s:"/".join(f"{100*float((s>=l).mean()):.0f}" for l in L)
    for k,g in [(f"{p} {y}",g) for (p,y),g in T.groupby(["place","year"])]+([("ALL",T)] if T.groupby(["place","year"]).ngroups>1 else []): print(f"{tag} {k}: {len(g)} people; found % at 1/2/5/10/20/50 per km2: as the search gives it {f(g.s)}; as if alone {f(g.s_alone)}; seen by the first look {100*float((g.s1>=F.lim1).mean()):.0f}")
