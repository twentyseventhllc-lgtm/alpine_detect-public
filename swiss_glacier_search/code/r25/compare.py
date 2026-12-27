"""compare.py: verdicts of the four strict checkers of 2025 against the private key: tests caught, real open things (strongest first)"""
import pandas as pd,os,sys
K=pd.read_csv("check_key_private.csv"); A=[]
for p in (1,2,3,4):
    f=f"check{p}/verdicts.csv"
    if not os.path.exists(f): print("part",p,"no verdicts yet"); continue
    v=pd.read_csv(f); v["part"]=p; A.append(v)
V=pd.concat(A); D=K.merge(V,on=["part","k"],how="left"); D.to_csv("compared.csv",index=False)
for p,g in D.groupby("part"):
    t=g[g.test==1]; print("part",p,"things",len(g),"judged",int(g.verdict.notna().sum()),"tests",len(t),"open",int((t.verdict=="open").sum()),"living",int((t.verdict=="living").sum()),"missed:",t[~t.verdict.isin(["open","living"])][["k","kind","clothing","light","verdict"]].values.tolist())
R=D[(D.test==0)&(D.verdict=="open")].copy(); R["s"]=R.p_remains+.35*R.p_gear; print("real open",len(R)); print(R.sort_values("p_remains",ascending=False)[["part","k","E","N","flight","p_remains","p_gear","p_living_or_installation","p_natural","size","why"]].round({"E":1,"N":1}).to_string(max_colwidth=170))
