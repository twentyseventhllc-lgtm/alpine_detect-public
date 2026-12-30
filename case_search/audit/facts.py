"""Trace the starting facts of the mission to files. Prints one line per fact."""
import pandas as pd, numpy as np, re
R="swiss_glacier_search/"; f=pd.read_csv(R+"missing_persons/found.csv"); m=pd.read_csv(R+"missing_persons/missing.csv"); o=pd.read_csv(R+"places/open_places.csv"); c=pd.read_csv(R+"coverage/searched_squares.csv.gz")
def yr(s, end=False):
    s=str(s); q=re.findall(r"(\d{4})(?:-(\d\d))?(?:-(\d\d))?",s); a=q[0]; return int(a[0])+((int(a[1] or 7)-1)+(int(a[2] or 15)-1)/30.4)/12
f["t0"]=f.missing_since.map(yr); f["t1"]=f.found.map(yr); f["gap"]=(f.t1-f.t0).round(1); f["both"]=~f.missing_since.str.contains("about")
print("finds",len(f),"| both dates known",f.both.sum(),"| gap>=19",((f.gap>=19)&f.both).sum(),"| gap>=18.5",((f.gap>=18.5)&f.both).sum()); print(f[f.gap>15][["found","place","missing_since","gap","both"]].to_string(index=False))
print("missing rows",len(m),"| 2017-07-08 in table:",m.missing_since.str.contains("2017-07-08").any())
p=pd.to_numeric(o.chance_human_remains,errors="coerce"); print("places",len(o),"| sum of remains chances",round(p.sum(),2),"| without the first (Trift)",round(p.iloc[1:].sum(),2),"| not numeric",p.isna().sum())
B=dict(Corbassiere=(2584500,2592500,1089000,1101000),Morteratsch=(2788000,2795000,1138000,1147500),Rottal=(2637500,2641500,1150500,1156500),Aletsch2012=(2647200,2649200,1145300,1147300),Breithorn=(2624000,2626000,1087500,1091500),Trift=(2641500,2644000,1108500,1110500))
for k,(e0,e1,n0,n1) in B.items():
    q=c[(c.E_west>=e0)&(c.E_west<e1)&(c.N_south>=n0)&(c.N_south<n1)]; print(k,{a:round(b,2) for a,b in q.groupby("search").km2_searched.sum().items()})
