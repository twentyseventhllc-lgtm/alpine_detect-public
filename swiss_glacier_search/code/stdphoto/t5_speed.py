import sys,time; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; from concurrent.futures import ThreadPoolExecutor
T=[(k,v[0][1]) for k,v in sorted(tiles().items())][::97][:16]
def one(q):
    k,u=q; t=time.time(); p=page(u)[1]; t1=time.time(); r=int(len(p[0].dataoffsets)//40*.45); o,c=p[0].dataoffsets,p[0].databytecounts; i=r*40; a=o[i]; n=o[i+79]+c[i+79]-a; b=fastread.rng(u,a,n); t2=time.time(); return round(t1-t,2),n/1e6,round(t2-t1,2)
for par in (1,4,8):
    q,T=T[:par],T[par:]; t=time.time()
    with ThreadPoolExecutor(par) as p: R=list(p.map(one,q))
    d=time.time()-t; print(par,"at once: header s",[r[0] for r in R],"MB",[round(r[1],1) for r in R],"s",[r[2] for r in R],"together",round(sum(r[1] for r in R)/max(r[2] for r in R),2),"MB/s")
