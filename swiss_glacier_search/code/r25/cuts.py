"""cuts.py: how many 2025 things must be looked at for which share of the painted remains"""
import os,sys; S="/data/glacier_work"; os.environ["R46_OUT"]=S+"/search/r25/"; sys.path.insert(0,S+"/search/r46/"); sys.argv=["final46.py","2025:4000"]
import final46 as f, numpy as np, pandas as pd
R=f.load(); print({k:(len(a),len(b)) for k,(a,b) in R.items()})
for n in (1500,2500,3500,4500,5400,6500,8000,10000):
    A,cut,d,loss=f.choose(R,2025,n); M=f.painted_state(R,cut,2025); s=M[M.light=="sun"]; print(n,"things",len(A),"A/B",int(A.A.sum()),int((~A.A.astype(bool)).sum()),"| lost at cut",round(loss,3),"| overall sun",round(s.kept.mean(),3),s.groupby("kind").kept.mean().round(3).to_dict(),"| shade",round(M[M.light!="sun"].kept.mean(),3))
