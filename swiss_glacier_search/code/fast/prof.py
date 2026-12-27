import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,time,pickle; S="/data/glacier_work"; sys.path[:0]=[S+"/search/soft",S+"/search/score/colour",S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd,cProfile,pstats,sweep4,nirsweep3 as N,fastread,resource
O=S+"/search/score/colour/out/ns3_2025"; L=[l.split() for l in open(O+"_ir.done")]; L=[l for l in L if l[2]!="none" and float(l[3])>.03]; r=np.random.default_rng(3); P=[L[i] for i in r.permutation(len(L))[:4]]; C=[]
for l in P:
    e,n,f=int(l[0]),int(l[1]),l[2]; a=resource.getrusage(resource.RUSAGE_SELF); t=time.time(); d=fastread.read(N.K[f]["nrgb"],e-6.,n-6.,e+206.,n+206.,conns=6); b=resource.getrusage(resource.RUSAGE_SELF); print(e,n,f,"read: %.1f s, processor %.2f s"%(time.time()-t,b.ru_utime+b.ru_stime-a.ru_utime-a.ru_stime),d["img"].dtype,d["img"].shape,flush=True); C.append((e,n,f,d))
pickle.dump(C,open(S+"/search/fast/cells4.pkl","wb"))
def ir():
    for e,n,f,d in C: ir.T.append(N.infra(d,"NRGB",f,e,n))
ir.T=[]
def col():
    for e,n,f,d in C: T=N.colscan(d,N.bands(f,"nrgb"),e,n,e+200,n+200,f); col.T.append(N.judge(T.assign(file="nrgb") if len(T) else T,e,n,e+200,n+200))
col.T=[]
for g in (ir,col):
    t=time.process_time(); p=cProfile.Profile(); p.enable(); g(); p.disable(); print("\n==",g.__name__,"processor time per cell %.2f s"%((time.process_time()-t)/len(C)),[len(x) if g is ir else len(x[0]) for x in g.T]); pstats.Stats(p).sort_stats("tottime").print_stats(14)
