import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,time,pickle,importlib.util; S="/data/glacier_work"; sys.path[:0]=[S+"/search/fast",S+"/search/soft",S+"/search/score/colour",S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd,nirsweep3 as N,sweep4,sweep5; C=pickle.load(open(S+"/search/fast/cells4.pkl","rb")); O=S+"/search/score/colour/out/ns3_2025_ir.csv"; T=pd.read_csv(O,low_memory=False)
for e,n,f,d in C:
    t=time.process_time(); a=sweep4.infra(d,"NRGB",f,e,n); t1=time.process_time(); b=sweep5.infra(d,"NRGB",f,e,n); t2=time.process_time(); same=(len(a)==len(b)) and (len(a)==0 or a.reset_index(drop=True).equals(b.reset_index(drop=True))); o=T[(T.flight==f)&(T.E>=e)&(T.E<e+200)&(T.N>=n)&(T.N<n+200)]; q=len(o)==len(b) and (len(o)==0 or np.allclose(o.E.values.astype(float),b.E.values.astype(float)) and np.allclose(o.z.values.astype(float),b.z.values.astype(float)))
    print(e,n,"old and new the same:",same,"| same as saved on disk:",q,len(o),len(b),"| old %.2f s, new %.2f s"%(t1-t,t2-t1))
