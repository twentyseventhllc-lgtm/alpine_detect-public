"""common.py NAME: the common final test (120 windows of plain 2024 pictures with 3 painted things each, S/search/r46/paint, typ 24p) in direct comparison with the colour search, thing by thing. Before: measure.py NAME windows r24p and the raw test cells of NAME (rawtest.py score NAME).
A thing counts as found by the network when its number is above the limit and the same place of the untouched picture is not."""
import sys,os; ME=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,ME); import numpy as np,pandas as pd; from measure import loadcells
name=sys.argv[1]; T=pd.read_csv(f"{ME}/out/m_{name}_r24p.csv"); A,K=loadcells(name); T["c"]=T.found_colour.astype(str).str.lower().eq("true"); RT=(2,5,10,12.4,20,50)
def lim(z,km,r): q=np.sort(np.asarray(z))[::-1]; return float(q[min(len(q)-1,max(0,int(round(r*km))-1))])
L={"all years":{r:lim(A.z,K.km2.sum(),r) for r in RT}}; k=K[K.year==2024].km2.sum(); L["only 2024 cells"]={r:lim(A[A.year==2024].z,k,r) for r in RT}; print("limits:",{a:{r:round(v,2) for r,v in b.items()} for a,b in L.items()},"; 2024:",round(k,2),"km2"); print("colour search: 12.4 things per km2 on the plain pictures of 2024")
rng=np.random.default_rng(0); W=T.id.values; U=np.unique(W)
for lab,m in (("all",np.ones(len(T),bool)),("sunlit",(T.light=="sun").values),("shade",(T.light=="shade").values)):
    for a,b in L.items():
        print(f"{lab}, limits from {a}: network at {'/'.join(map(str,RT))} per km2 | colour search")
        for q in ("ALL","whole","half","bundle","torn"):
            g=T[m&((T.kind==q).values if q!="ALL" else True)]; print(f"   {q:7s} {len(g):4d}  "+" / ".join(f"{100*((g.s>=b[r])&(g.s0<b[r])).mean():.0f}" for r in RT)+f"  | {100*g.c.mean():.0f} %")
b=L["only 2024 cells"]; f=((T.s>=b[12.4])&(T.s0<b[12.4])).values; print("same things at 12.4 per km2: both",(f&T.c).sum(),"only network",(f&~T.c).sum(),"only colour",(~f&T.c).sum(),"neither",(~f&~T.c).sum()); d=[]
for _ in range(2000):
    u=rng.choice(U,len(U)); n=pd.Series(u).value_counts(); w=pd.Series(W).map(n).fillna(0).values; d.append(((f*w).sum()-(T.c.values*w).sum())/w.sum()*100)
print("difference network - colour in points (range over windows, 95 %):",np.quantile(d,[.025,.5,.975]).round(1)); print("by clothing at 12.4:",{k:(round(100*float(f[(T.clothing==k).values].mean())),round(100*float(g.c.mean()))) for k,g in T.groupby("clothing")}); print("by surface at 12.4:",{k:(round(100*float(f[(T.surface==k).values].mean())),round(100*float(g.c.mean()))) for k,g in T.groupby("surface")})
