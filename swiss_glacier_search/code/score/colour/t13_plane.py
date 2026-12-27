"""t13_plane.py: real spots of the tuning cells (per km2) against painted cloth, colour class by colour class, in steps of strength s and z"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]
import pandas as pd,numpy as np; import t10_tune as t; pd.set_option("display.width",230)
R=pd.read_csv(t.O+"painted.csv"); R=R[R.seen==1]; A=[]; km=0
for g in sys.argv[1:]: T,k=t.load(g); T["tag"]=g; A.append(T); km+=k
A=pd.concat(A); print("km2",round(km,2),"spots",len(A)); base=lambda q: (q.bright>=.5)&((q.own_r+q.own_g+q.own_b)/3>=.12)&(q.net>=.4)&(q.opp<=.8)&(q.ownc>=.35)&(q.n15<=5)
for c in ("red","pink","orange","yellow","green","turquoise","blue","violet"):
    a=A[(A.cls==c)&base(A)]; r=R[(R.cls==c)&base(R)]; print("==",c,"| painted",len(r),"| rows s >=, columns z >=: real things per km2 / share of the painted")
    print(pd.DataFrame({z:{s:f"{((a.s>=s)&(a.z>=z)).sum()/km:.1f} / {((r.s>=s)&(r.z>=z)).mean():.2f}" for s in (.2,.25,.3,.35,.4,.45,.5,.6)} for z in (6,8,10,12,15,20)}).to_string())
