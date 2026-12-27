"""choose_table.py TAG TAG ...: compares networks on the cells and painted windows that all of them have seen, also with other strengths of the crowd rule (from the number before it)"""
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from table25 import *
tags=sys.argv[1:]; C={t:cells(t,"a","all") for t in tags}; both=set.intersection(*[set(zip(k.E,k.N,k.year)) for _,k in C.values()]); PT={t:painted(t,"a") for t in tags}; ids=set.intersection(*[set(t.id) for t in PT.values()]); print(len(both),"cells",len(ids),"windows")
for t in tags:
    a,k=C[t]; a=a[[x in both for x in zip(a.E,a.N,a.year)]].copy(); k=k[[x in both for x in zip(k.E,k.N,k.year)]]; T=PT[t][PT[t].id.isin(ids)]; r=T[T.what=="remains"].copy()
    for c0,c1 in ((.4,2.),(0,0),(.2,2),(.4,4),(.6,2),(.6,4)):
        if "zraw" in a:
            a["z"]=np.where(a.zraw>-20,a.zraw-c0*np.log1p(np.maximum(a.n20-c1,0)),a.zraw); r["s"]=np.where(r.sraw>-20,r.sraw-c0*np.log1p(np.maximum(r.n20-c1,0)),r.sraw)
        L=lim(a,k); print(t,f"crowd {c0},{c1}",round(k.km2.sum(),2),"km2 limits",L,"all",share(r,L),"| "+" | ".join(f"{q} {share(g,L)}" for q,g in r.groupby("kind"))+" || "+" | ".join(f"{q} {share(g,L)}" for q,g in r.groupby("ground")))
