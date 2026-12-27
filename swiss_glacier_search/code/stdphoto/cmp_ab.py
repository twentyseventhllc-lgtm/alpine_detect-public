import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from table25 import *
tag=sys.argv[1]; A={},{}
Ks=[cells(tag,m)[1] for m in "ab"]; both=set(zip(Ks[0].E,Ks[0].N))&set(zip(Ks[1].E,Ks[1].N)); print(len(both),"cells seen by both")
for m in "ab":
    a,k=cells(tag,m); a=a[[x in both for x in zip(a.E,a.N)]]; k=k[[x in both for x in zip(k.E,k.N)]]; km=k.km2.sum(); L=lim(a,k); T=painted(tag,m); T=T[T.id.isin(set(painted(tag,"a").id)&set(painted(tag,"b").id))]; r=T[T.what=="remains"]; print(m,round(km,2),"km2 limits",L,"counted",[round(float((a.z>=l).sum()/km),1) for l in L]); print("   all",share(r,L),"| "+" | ".join(f"{q} {share(g,L)}" for q,g in r.groupby("kind"))); print("   "+" | ".join(f"{q} {share(g,L)}" for q,g in r.groupby("clothing"))); print("   "+" | ".join(f"{q} {share(g,L)}" for q,g in r.groupby("ground")),"| "+" | ".join(f"{q} {share(g,L)}" for q,g in r.groupby("light")))
