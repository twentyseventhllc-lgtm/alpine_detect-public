# the new reader must give the same spots as the old run on cells that the old run finished
import sys,json,time; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import pandas as pd, numpy as np, nirsweep2 as n
D=[l.split() for l in open(S+"/search/out/nirsweep_2025.done")]; T=pd.read_csv(S+"/search/out/nirsweep_2025.csv"); D=[d for d in D if d[2]!="none" and float(d[3])>.02][5:60:11]
for e,m,fid,k in D:
    t=time.time(); e,m=int(e),int(m); z=n.work(((e,m),[fid])); a=z[4]; b=T[(T.E>=e)&(T.E<e+200)&(T.N>=m)&(T.N<m+200)&(T.flight==fid)]
    print(fid,e,m,"new",len(a),"old",len(b),"same" if len(a)==len(b) and (len(a)==0 or np.allclose(np.sort(a.E),np.sort(b.E))) else "DIFFERENT",round(time.time()-t,1),"s",flush=True)
