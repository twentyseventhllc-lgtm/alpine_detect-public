"""passes.py: order of the plain-photo search. A = cells never seen in infrared (2024 infrared part, 2025, 2026), best flight (late in the season, whole cell, newest); B = the same cells, second best year; C = cells seen in infrared, best other year. -> A_YEAR.csv ... (E,N) for netsweep cells=; all.csv"""
import pandas as pd,numpy as np
S="/data/glacier_work/search/"; O=S+"score/colour/out/"; P=S+"net/passes/"
def done(n):
    d={}
    for l in open(O+n):
        a=l.split()
        if len(a)>=4: k=(int(a[0]),int(a[1])); d[k]=d.get(k,0)+float(a[3]) if n!="x" else 0
    return d
I=pd.read_csv(S+"stdphoto/cells.csv").set_index(["E","N"]); IR={}
for n in ("ns3_2025_ir.done","ns3_2024i_ir.done","ns3_2026_ir.done"):
    for k,v in done(n).items(): IR[k]=max(IR.get(k,0),v)
R=[]
for y in range(2018,2025):
    for r in pd.read_csv(f"{S}net/data/cells_{y}.csv",keep_default_na=False).itertuples():
        d=int(r.f1[9:11])*100+int(r.f1[12:14]); late=1. if 810<=d<=920 else .8 if 801<=d<=930 else .5; R.append((int(r.E),int(r.N),y,r.f1,float(r.c1),float(r.res1),d,late*min(1,float(r.c1)/.9)*.93**(2024-y)*(1 if float(r.res1)<.12 else .5)))
R=pd.DataFrame(R,columns="E,N,year,flight,cover,res,day,value".split(",")); R["ice"]=[I.km2.get((a,b),0.) for a,b in zip(R.E,R.N)]; R["ir"]=[IR.get((a,b),0.) for a,b in zip(R.E,R.N)]; R["seen_ir"]=R.ir>=.6*R.ice; R=R[R.ice>0].sort_values("value",ascending=False); R["rank"]=R.groupby(["E","N"]).cumcount(); R["set"]=np.where(R.seen_ir,np.where(R["rank"]==0,"C","D"),np.where(R["rank"]==0,"A",np.where(R["rank"]==1,"B","E"))); R.to_csv(P+"all.csv",index=False)
for s,g in R.groupby("set"): print(s,len(g),"cells",round(g.ice.sum(),1),"km2 | by year",g.year.value_counts().sort_index().to_dict(),"| late",round(((g.day>=810)&(g.day<=920)).mean(),2),"| res>.12:",int((g.res>.12).sum()))
for (s,y),g in R.groupby(["set","year"]): g[["E","N"]].to_csv(f"{P}{s}_{y}.csv",index=False)
u=R.drop_duplicates(["E","N"]); print("union 2018-2024",len(u),"cells",round(u.ice.sum(),1),"km2; infrared seen km2",round(sum(v for v in IR.values()),1)); T=I.reset_index(); s=set(zip(u.E,u.N))|{k for k,v in IR.items() if v>.005}; m=[(a,b) not in s for a,b in zip(T.E,T.N)]; print("cells never on a glacier flight 2018-2026:",sum(m),"with",round(T.km2[m].sum(),1),"km2 of ice + 60 m, ice",round(T.ice[m].sum(),1))
T[m].to_csv(P+"never.csv",index=False)
