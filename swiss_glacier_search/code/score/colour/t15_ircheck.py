"""t15_ircheck.py: the infrared part of nirsweep3 against the table of nirsweep2 (2025): same cells, same flight, same spots?"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd; import nirsweep3 as n3
D=pd.read_csv(S+"/search/out/nirsweep_2025.csv",low_memory=False); 
for c in D.columns[:-1]: D[c]=pd.to_numeric(D[c],errors="coerce")
done=[l.split() for l in open(S+"/search/out/nirsweep_2025.done")]; done={(int(a[0]),int(a[1])):(a[2],float(a[3])) for a in done if len(a)==4}; C=n3.jobs("2025","ir","nrgb"); L=[c for c in C if c in done and done[c][1]>.03]; r=np.random.default_rng(int(sys.argv[2]) if len(sys.argv)>2 else 5); same=0; tot=0
for i in r.permutation(len(L))[:int(sys.argv[1])]:
    c=L[i]; e,n,out,x,dt=n3.work((c,C[c],["ir"],8))
    if out is None: print(c,"ERR",x); continue
    fid,km,T,_=out["ir"]; q=D[(D.E>=e)&(D.E<e+200)&(D.N>=n)&(D.N<n+200)&(D.flight==done[c][0])].drop_duplicates(["E","N"]); T=T.sort_values(["E","N"]).reset_index(drop=True) if len(T) else T; q=q.sort_values(["E","N"]).reset_index(drop=True); ok=len(T)==len(q) and (len(T)==0 or (np.allclose(T.E,q.E) and np.allclose(T.nir_r,q.nir_r,atol=1e-4) and np.allclose(T.area,q.area)))
    print(c,"flight now",fid,"before",done[c][0],"| km2",round(km,4),done[c][1],"| spots now",len(T),"before",len(q),"| same" if ok else "| DIFFERENT",f"{dt:.1f} s",flush=True)
