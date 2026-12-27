"""best.py : for every never-flown square the best other photo year (least white, truly different picture from the newest one) -> best.csv (E,N,km2,ice,y1,w1,y2,w2,corr,gain,seen2)"""
import pandas as pd,numpy as np
R=pd.read_csv("cellyears.csv"); P=pd.read_csv("pairs.csv"); N=pd.read_csv("../../net/passes/never.csv")[["E","N","km2","ice"]]
R=R[R.hole<.5]; a=R.sort_values(["E","N","year"],ascending=[1,1,0]); f=a.groupby(["E","N"]).first().reset_index()[["E","N","year","white","tex"]].rename(columns=dict(year="y1",white="w1",tex="t1"))
o=a.merge(f[["E","N","y1"]],on=["E","N"]); o=o[o.year<o.y1]; o=o.merge(P.rename(columns=dict(yA="y1",yB="year")),on=["E","N","y1","year"],how="left"); same=o["corr"]>.9; print("cells whose next year is the same picture:",same.sum()); o=o[~same]
o["s"]=o.white+.01*(2025-o.year); b=o.sort_values("s").groupby(["E","N"]).first().reset_index()[["E","N","year","white","tex","corr"]].rename(columns=dict(year="y2",white="w2",tex="t2"))
B=N.merge(f,on=["E","N"],how="left").merge(b,on=["E","N"],how="left"); B["gain"]=(B.km2*(B.w1-B.w2).clip(lower=0)).round(4); B["seen2"]=(B.km2*(1-B.w2)).round(4); B["seen1"]=(B.km2*(1-B.w1)).round(4); B.to_csv("best.csv",index=False)
print(len(B),"no other year",B.y2.isna().sum(),"area seen bare 1st",B.seen1.sum().round(0),"2nd",B.seen2.sum().round(0),"gain",B.gain.sum().round(1)); print(B.groupby("y2").agg(n=("E","size"),km2=("km2","sum"),gain=("gain","sum"),seen2=("seen2","sum")).round(1).to_string())
k2=o.sort_values("year",ascending=False).groupby(["E","N"]).first().reset_index(); q=N.merge(k2[["E","N","white","year"]],on=["E","N"],how="left"); q["seen"]=q.km2*(1-q.white); print("second newest year instead: seen",q.seen.sum().round(0))
B=B.sort_values("seen2",ascending=False); c=B.seen2.cumsum()/B.seen2.sum(); print("cells for 50/70/80/90/95 % of the bare area:",[(c<x).sum() for x in (.5,.7,.8,.9,.95)])
