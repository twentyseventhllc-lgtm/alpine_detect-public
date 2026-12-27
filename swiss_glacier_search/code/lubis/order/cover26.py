"""cover26.py: which open spots are on original single photos of 2026; smallest set of photos that shows them (weight = p_remains)"""
import sys; S="/data/glacier_work/search/"; sys.path[:0]=[S,S+"lubis"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd,place; from find import load,covering; from concurrent.futures import ThreadPoolExecutor as TP
d=pd.read_csv(S+"lubis/order/open_all.csv")
with TP(6) as t: d["Z"]=list(t.map(lambda r:place.height(r.E,r.N),d.itertuples()))
L=load(); C={}; n=[]; best=[]; days=[]
for i,r in enumerate(d.itertuples()):
    q=covering(L,r.E,r.N,float(r.Z),edge=700); C[i]=set(q.feature_id); n.append(len(q)); days.append(" ".join(sorted(set(q.capture_time.str[:10])))); best.append(q.sort_values("gsd").feature_id.iloc[0] if len(q) else "")
d["n26"],d["days26"],d["best"]=n,days,best; d.to_csv(S+"lubis/order/open_cover.csv",index=False); print(len(d),"spots;",int((d.n26>0).sum()),"on 2026 photos"); print(d[d.n26>0][["E","N","when","p_remains","p_gear","src","n26","days26","note"]].assign(note=lambda x:x.note.str[:70]).to_string())
left={i for i in C if C[i]}; out=[]
while left:
    cnt={}
    for i in left:
        for f in C[i]: cnt[f]=cnt.get(f,0)+d.p_remains[i]+.001
    f=max(cnt,key=cnt.get); hit=sorted(i for i in left if f in C[i]); out.append((f,round(cnt[f],3),len(hit),"; ".join(f"{d.E[i]:.0f}/{d.N[i]:.0f}({d.p_remains[i]:.2f})" for i in hit))); left-=set(hit)
o=pd.DataFrame(out,columns=["photo","sum_p","spots","which"]); o.to_csv(S+"lubis/order/photos.csv",index=False); print(o.to_string())
