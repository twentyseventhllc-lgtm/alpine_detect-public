import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]
import pandas as pd,numpy as np; import t10_tune as t; pd.set_option("display.width",230)
R=pd.read_csv(t.O+"painted.csv"); R=R[R.seen==1]; A=[]; km=0
for g in sys.argv[1:]: T,k=t.load(g); T["tag"]=g; A.append(T); km+=k
A=pd.concat(A); print("km2",round(km,2)); base=lambda q: (q.bright>=.35)&((q.own_r+q.own_g+q.own_b)/3>=.12)&(q.net>=.4)&(q.opp<=.8)&(q.ownc>=.35)&(q.n15<=5)
for zz in (8,12):
    for c in ("blue",):
        a=A[(A.cls==c)&base(A)&(A.z>=zz)]; r=R[(R.cls==c)&base(R)]; print("==",c,"z>=",zz,"| painted",len(r),"| rows s >=, columns B >=")
        print(pd.DataFrame({z:{s:f"{((a.s>=s)&(a.B>=z)).sum()/km:.1f} / {((r.z>=zz)&(r.s>=s)&(r.B>=z)).mean():.2f}" for s in (.2,.25,.3,.35,.4,.45,.5,.6,.7)} for z in (.4,.6,.7,.75,.8,.85,.9,1.)}).to_string())
r=R[R.cls=="blue"]; print(r.groupby("col")[["s","z","R","G","B","bright","hue","ownc"]].median().round(2).to_string()); a=A[(A.cls=="blue")&base(A)&(A.z>=8)&(A.s>=.3)]; print(a.groupby("tag").size().to_dict()); print(a[["tag","s","z","hue","R","G","B","bright","area","n15","net","ownc","NIR","cell"]].sort_values("s",ascending=False).head(30).to_string())
