"""eqpeople.py TAG[:PEOPLETAG] ...: networks compared at equal false finds on the cells all of them have seen: painted remains and real people (as if alone / as the search gives it)"""
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from table25 import *
tags=sys.argv[1:]; C={t:cells(t,"a","all") for t in tags}; both=set.intersection(*[set(zip(k.E,k.N,k.year)) for _,k in C.values()]); print(len(both),"cells")
for t in tags:
    a,k=C[t]; a=a[[x in both for x in zip(a.E,a.N,a.year)]]; k=k[[x in both for x in zip(k.E,k.N,k.year)]]; L=lim(a,k); s=f"{t}: {k.km2.sum():.2f} km2, limits {L}"
    f=lambda s:"/".join(f"{100*float((s>=l).mean()):.0f}" for l in L)
    for w in glob.glob(f"{O}/out/w_{t}_a_test25*.csv")[:1]: T=pd.read_csv(w); r=T[T.what=="remains"]; s+=f" | painted {share(r,L)} ({len(r)})"
    for n in ("","_jj","_extra"):
        p=f"{O}/out/p_{t}_a{n}.csv"
        if os.path.exists(p):
            q=pd.read_csv(p); s+=f" | people{n} {f(q.s)}"+(f", alone {f(q.s_alone)}" if "s_alone" in q else "")
    print(s)
