import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,time; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd; from icenow import on
t0=time.time(); D=pd.read_csv(S+"/search/out/nirsweep_2025.csv",low_memory=False); print(len(D),"rows",D.dtypes.to_dict(),round(time.time()-t0,1))
for c in D.columns[:-1]: D[c]=pd.to_numeric(D[c],errors="coerce")
print("bad rows",D[["E","N","NIR","R","G"]].isna().any(axis=1).sum()); D=D.dropna(subset=["E","N","NIR","R","G"]).drop_duplicates(["E","N","flight"]).reset_index(drop=True); print(len(D))
a=on(D.E,D.N,0); b=on(D.E,D.N,6)&~a; print("A",a.sum(),"B",b.sum(),"C",(~a&~b).sum(),round(time.time()-t0,1))
print(D[a][["area","length","width","nir_r","top","share","NIR","R","G","B","bgq"]].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).round(3).to_string())
print(D[b][["area","length","width","nir_r","top","share","NIR","R","G","B","bgq"]].describe(percentiles=[.01,.05,.25,.5,.75,.95,.99]).round(3).to_string())
print(D[a].flight.value_counts().head(50).to_string())
