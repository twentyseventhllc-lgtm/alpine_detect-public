import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]
import pandas as pd,numpy as np; import t10_tune as t, colscan as c
R=pd.read_csv(t.O+"painted.csv"); R=R[R.seen==1]; N=len(pd.read_csv(t.O+"painted.csv")); D={g:t.load(g) for g in t.TAGS}
def show(name,rule):
    c.RULE=rule; out=[]; al=[]
    for g,(T,km) in D.items(): k=c.keep(T); out.append(f"{g} {k.sum()/km:.0f}"); al.append(T[k])
    A=pd.concat(al); KM=sum(k for _,k in D.values()); r=R[c.keep(R)]; print(name,"| things per km2:",", ".join(out),"| all %.1f"%(len(A)/KM),{a:round(b/KM,1) for a,b in A.cls.value_counts().items()},"| painted found %.2f"%(len(r)/N),"| by colour",{a:round(float(b),2) for a,b in (r.groupby("col").size()/pd.read_csv(t.O+"painted.csv").groupby("col").size()).items()})
b=dict(c.RULE); show("now",b)
n=dict(red=(.16,6.,12,40),pink=(.16,6.,12,40),orange=(.25,7.5,6,15),yellow=(.2,7.5,6,15),green=(.2,7.5,6,15),turquoise=(.22,6.5,6,12),blue=(.25,7.,6,10),violet=(.18,6.5,6,12)); show("step2",n)
show("step2b",dict(n,red=(.17,6.5,12,40),pink=(.17,6.5,12,40)))
show("step3",dict(n,orange=(.22,7.,8,20),yellow=(.18,7.,8,20),green=(.18,7.,8,20),turquoise=(.2,6.,8,15),blue=(.22,6.5,8,15),violet=(.16,6.,8,15)))
