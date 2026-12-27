"""t3_pairs.py: the same stable ground (cells with 60 m margin only, no ice) on a sharp glacier flight (2023, 2024, 2025; 10 cm) and on the countrywide photos of all years -> fit/pairs.pkl : list of dict(E0,N1,kry=(flight,img),std={year:img})"""
import sys,json,pickle,time; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import pandas as pd,cv2
from concurrent.futures import ThreadPoolExecutor
fastread.pool(8); K={k["id"]:k["rgb"] for k in json.load(open(S+"/search/kry_all.json")) if k["rgb"]}; C=pd.read_csv(O+"/cells.csv").set_index(["E","N"]); J=[]
for y in (2023,2024,2025):
    T=pd.read_csv(f"{S}/search/net/data/cells_{y}.csv",keep_default_na=False); T=T[(T.res1.astype(float)<.12)&(T.c1.astype(float)>.95)]; T["ice"]=[C.ice.get((a,b),1.) for a,b in zip(T.E,T.N)]; T["km"]=[C.km2.get((a,b),0.) for a,b in zip(T.E,T.N)]; q=T[(T.ice<.0004)&(T.km>.012)]; T["blk"]=(T.E//5000).astype(str)+"_"+(T.N//5000).astype(str); q=T.loc[q.index].sample(frac=1,random_state=1).drop_duplicates("blk").head(18); J+=[(y,int(a),int(b),f) for a,b,f in zip(q.E,q.N,q.f1)]
print(len(J),"pairs"); 
def one(j):
    y,e,n,f=j
    try:
        d=fastread.read(K[f],e+48,n+48,e+152,n+152,conns=3); a=d["img"][...,:3]; dx,dy=int(round((e+48.8-d["E0"])/.1)),int(round((d["N1"]-(n+151.2))/.1)); a=a[dy:dy+1024,dx:dx+1024]
        if abs(d["res"]-.1)>.002 or a.shape[:2]!=(1024,1024): return None
        R={}
        for yy,_ in tiles().get(((e+100)//1000,(n+100)//1000),[]): b,v,_=read(e+48.8,n+48.8,e+151.2,n+151.2,0,yy,3); R[yy]=b
        return dict(E0=e+48.8,N1=n+151.2,flight=f,kry=a.copy(),std=R)
    except Exception as x: return repr(x)[:100]
t0=time.time()
with ThreadPoolExecutor(3) as p: R=list(p.map(one,J))
print([r for r in R if not isinstance(r,dict)]); R=[r for r in R if isinstance(r,dict)]; pickle.dump(R,open(O+"/fit/pairs.pkl","wb"),protocol=5); print(len(R),round(time.time()-t0),"s")
