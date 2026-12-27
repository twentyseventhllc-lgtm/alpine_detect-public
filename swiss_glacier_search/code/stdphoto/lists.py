"""lists.py: which cells are read for training and for the test -> list_test.csv, list_train.csv (E,N,km2,ice,year,set,part). part new = cells never on a glacier flight, newest photo (what the search will see); old = any cell, photos of older years"""
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; from split25 import side; import pandas as pd
N=pd.read_csv(S+"/search/net/passes/never.csv"); C=pd.read_csv(O+"/cells.csv"); T=tiles(); nk=set(zip(N.E,N.N))
for D in (N,C): D["side"]=[side(a,b) for a,b in zip(D.E,D.N)]; D["blk"]=[f"{int(a)//5000}_{int(b)//5000}" for a,b in zip(D.E,D.N)]; D["years"]=[tuple(y for y,_ in T.get((a,b),[])) for a,b in zip(D.tE,D.tN)]
print("never cells by side",N.groupby("side").agg(n=("km2","size"),km2=("km2","sum"),blocks=("blk","nunique")).to_string())
def spread(q,n,seed,per):
    q=q.sample(frac=1,random_state=seed); q["k"]=q.groupby("blk").cumcount(); return q[q.k<per].sample(frac=1,random_state=seed+1).head(n)
A=N[(N.side=="test")&(N.km2>.004)&(N.years.str.len()>0)].copy(); A["year"]=[y[0] for y in A.years]; a=spread(A,340,1,8); a["part"]="new"; R=[a]
for y in range(2017,2023):
    q=C[(C.side=="test")&(C.km2>.004)&np.array([y in v for v in C.years])].copy(); q["year"]=y; q=spread(q,20,y,2); q["part"]="old"; R.append(q)
t=pd.concat(R).drop_duplicates(["E","N","year"]); t["set"]="test"; t=t.sample(frac=1,random_state=3); t[["E","N","km2","ice","year","set","part","blk"]].to_csv(O+"/list_test.csv",index=False); print("test",t.groupby(["part","year"]).agg(n=("km2","size"),km2=("km2","sum"),blocks=("blk","nunique")).to_string(),t.blk.nunique(),"blocks")
A=N[(N.side=="train")&(N.km2>.008)&(N.years.str.len()>0)].copy(); A["year"]=[y[0] for y in A.years]; a=spread(A,6000,1,60); a["part"]="new"; B=C[(C.side=="train")&(C.km2>.008)&(C.years.str.len()>0)].copy(); r=np.random.default_rng(2); B["year"]=[int(r.choice(v)) for v in B.years]; b=spread(B,3000,5,30); b["part"]="old"; a["o"]=np.arange(len(a))/2.; b["o"]=np.arange(len(b))*1.; t=pd.concat([a,b]).sort_values("o").drop_duplicates(["E","N","year"]); t["set"]="train"; t[["E","N","km2","ice","year","set","part","blk"]].to_csv(O+"/list_train.csv",index=False); q=t.head(900); print("train",len(t),"first 900:",q.groupby(["part","year"]).size().to_dict(),q.blk.nunique(),"blocks")
