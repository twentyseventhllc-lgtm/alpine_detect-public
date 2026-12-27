"""people_flights.py NET.pt [tag=] [side=test]: real living people of the glacier flights (10 cm; people_plain.csv, test blocks only), whole windows turned into the look of a 25 cm photo (style25.to25, random year of the search) -> number at each person (other people do not count as neighbours) -> out/pf_TAG.csv; with raw=1 the untouched 10 cm windows"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,time; O="/data/glacier_work/search/stdphoto"; S="/data/glacier_work"; sys.path[:0]=[O]; from look2 import *; from style25 import to25; import pandas as pd; sys.path.append(S+"/search/net/model"); from split import side
net=sys.argv[1]; opt=dict(a.split("=") for a in sys.argv[2:]); tag=opt.get("tag",os.path.basename(net)[:-3]); T=pd.read_csv(S+"/search/net/data/people_plain.csv"); T=T[(T.kind=="person")&(T.certainty>=.7)]; T["side"]=[side(e-.1,n-.1,.2) for e,n in zip(T.E,T.N)]; T=T[T.side==opt.get("side","test")]; F=open_net(net); R=[]; rng=np.random.default_rng(3); YR=[2023,2023,2023,2025,2025,2024]
for (w,fl),g in T.groupby(["window","flight"]):
    f=f"{S}/search/net/data/real/{w}.png"
    if not os.path.exists(f): continue
    a=cv2.imread(f)[...,::-1]; y=int(rng.choice(YR)); b=np.ascontiguousarray(a if opt.get("raw")=="1" else to25(np.ascontiguousarray(a),fl,y,rng)); K=np.zeros(b.shape[:2],np.uint8)
    for r in g.itertuples(): cv2.circle(K,(int(r.x),int(r.y)),13,1,-1)
    P=F.find(b,b.max(2)>0 if (a.max(2)==0).mean()>.01 else np.ones(b.shape[:2],bool),-6.,K>0)
    for r in g.itertuples(): q=[(z,z1) for c,d,z,z1 in P if np.hypot(c-r.y,d-r.x)<=15]; R.append((w,fl,y,r.E,r.N,*max(q,default=(-99.,-99.))))
R=pd.DataFrame(R,columns="window,flight,year,E,N,s,s1".split(",")); R=R.merge(T[["window","flight","E","N"]+[c for c in ("position","surface","clothing") if c in T]],on=["window","flight","E","N"],how="left").drop_duplicates(["flight","E","N"]); R.to_csv(f"{O}/out/pf_{tag}{'_raw' if opt.get('raw')=='1' else ''}.csv",index=False); L=[float(v) for v in opt.get("limits",".91/.71/.45/.25/.06/-.2").split("/")]
f=lambda q:"/".join(f"{100*float((q.s>=l).mean()):.0f}" for l in L); print(tag,"raw" if opt.get("raw")=="1" else "turned to 25 cm",len(R),"people in",R.window.nunique(),"windows:",f(R),"first look",round(100*float((R.s1>=F.lim1).mean())))
for c in ("position","surface"):
    if c in R: print("  ",c,"  ".join(f"{k}({len(g)}) {f(g)}" for k,g in R.fillna('-').groupby(c)))
