import json,pandas as pd,numpy as np
J="/data/internal"
rows=[json.loads(l) for l in open(J)]; lab={d["key"]:d["label"] for d in rows if d.get("type")=="started"}
F=[]
for d in rows:
    if d.get("type")=="result" and lab[d["key"]].startswith("look"):
        for f in d["result"]["flagged"]: F.append(dict(f,rev=int(lab[d["key"]][-1])))
F=pd.DataFrame(F); K=pd.read_csv("/data/glacier_work/search/r46/key_private.csv")
M=K.merge(F.rename(columns=dict(kind="fkind")),on=["sheet","index"],how="left"); M["rev"]=M.sheet//33+1; M["conf"]=M.confidence.fillna(0)
C=M[M.control=="yes"]; R=M[M.control!="yes"]
print("controls",len(C),"real",len(R))
for t in (.05,.15,.2,.3,.4,.5,.6): print("conf >=",t,"controls",round((C.conf>=t).mean(),3),C.assign(h=C.conf>=t).groupby("kind").h.mean().round(2).to_dict(),"| real tiles",int((R.conf>=t).sum()),round((R.conf>=t).mean(),3))
print(C.assign(h=C.conf>=.05).groupby(["rev","kind"]).h.agg(["mean","size"]).round(2).unstack().to_string())
print("real flagged by reviewer at .3/.5",R.groupby("rev").conf.agg([lambda x:(x>=.05).sum(),lambda x:(x>=.3).sum(),lambda x:(x>=.5).sum(),"size"]).to_string())
print("ranking: score only, controls vs real within lists, share of real tiles in top x")
for l,g in M.groupby("list"): print(l,len(g),"control",int((g.control=="yes").sum()),"flagged share by score third",g.assign(q=pd.qcut(g.score,3,labels=False,duplicates="drop"),h=g.conf>=.3).query("control!='yes'").groupby("q").h.mean().round(2).to_dict())
M.to_pickle("/data/glacier_work/search/r25/m46.pkl")
