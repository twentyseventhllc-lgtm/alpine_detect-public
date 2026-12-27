"""t3_pairs.py: the same stable ground (cells with 60 m margin only, no ice) on a sharp glacier flight (2023, 2024, 2025; 10 cm) and on the countrywide photos of all years -> fit/pairs.pkl : list of dict(E0,N1,kry=(flight,img),std={year:img})"""
import sys,json,pickle,time; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import pandas as pd,cv2
from concurrent.futures import ThreadPoolExecutor
fastread.pool(8); K={k["id"]:k["rgb"] for k in json.load(open(S+"/search/kry_all.json")) if k["rgb"]}; C=pd.read_csv(O+"/cells.csv").set_index(["E","N"]); J=[]
A=[]
for y in (2025,2024,2023,2022,2021,2020,2019):
    T=pd.read_csv(f"{S}/search/net/data/cells_{y}.csv",keep_default_na=False); T=T[(T.res1.astype(float)<.12)&(T.c1.astype(float)>.95)]; T["ice"]=[C.ice.get((a,b),1.) for a,b in zip(T.E,T.N)]; T["km"]=[C.km2.get((a,b),0.) for a,b in zip(T.E,T.N)]; T=T[(T.ice<.002)&(T.km>.008)]; T["ky"]=y; A.append(T)
A=pd.concat(A); A["sy"]=[tuple(v for v,_ in tiles().get((int(a)//1000,int(b)//1000),[])) for a,b in zip(A.E,A.N)]; A["blk"]=(A.E//5000).astype(str)+"_"+(A.N//5000).astype(str)
for sy in (2025,2024,2022):
    q=A[np.array([sy in v for v in A.sy])]; q=q.sample(frac=1,random_state=1); q["o"]=q.ky.map({2024:0,2025:0,2023:1,2022:2,2021:2,2020:3,2019:3}); q=q.sort_values("o",kind="stable"); q["k"]=q.groupby("blk").cumcount(); q=q[q.k<3].head(20); print(sy,len(q),q.groupby("ky").size().to_dict(),q.blk.nunique()); J+=[(int(y),int(a),int(b),f) for y,a,b,f in zip(q.ky,q.E,q.N,q.f1)]
J=sorted(set(J))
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
print([r for r in R if not isinstance(r,dict)]); R=[r for r in R if isinstance(r,dict)]; pickle.dump(R,open(O+"/fit/pairs2.pkl","wb"),protocol=5); print(len(R),round(time.time()-t0),"s")
