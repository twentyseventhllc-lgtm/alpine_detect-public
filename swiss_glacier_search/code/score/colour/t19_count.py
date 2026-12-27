"""t19_count.py TAG...: things per km2 under the present rules, from the tables of finished test runs (the weak table holds everything that looser rules would give)"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]
import pandas as pd,numpy as np,os; import colscan as c; O=S+"/search/score/colour/out/"; A=[]; tot=0
for t in sys.argv[1:]:
    if not os.path.exists(O+t+"_colour.done"): continue
    L=[l.split() for l in open(O+t+"_colour.done")]; km=sum(float(l[3]) for l in L); T=pd.concat([pd.read_csv(O+t+x) for x in ("_colour.csv","_colour_weak.csv") if os.path.exists(O+t+x)]); g=T[c.keep(T)].copy(); g["cell"]=(g.E//200*200).astype(int).astype(str)+"_"+(g.N//200*200).astype(int).astype(str); tot+=km; A.append(g.assign(tag=t)); print(t,len(L),"cells, km2",round(km,2),"| things",len(g),"= per km2",round(len(g)/km,1),"| with weak",round(len(T)/km),g.cls.value_counts().to_dict(),"| most in one cell",g.cell.value_counts().head(3).tolist())
A=pd.concat(A); print("all",round(tot,2),"km2",len(A),"things = per km2",round(len(A)/tot,1),A.cls.value_counts().to_dict()); A.to_csv(O+"counted.csv",index=False)
