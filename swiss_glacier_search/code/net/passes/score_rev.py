"""score_rev.py TAG: compares the reviewers' lists zoom_TAG/revN_flags.json with the private key key_TAG.csv -> rate for the hidden test bodies, and the real flagged things -> flags_TAG.csv (sorted by confidence)"""
import sys,json,glob,re,pandas as pd,numpy as np
tag=sys.argv[1]; K=pd.read_csv(f"key_{tag}.csv"); F=[]
for f in sorted(glob.glob(f"zoom_{tag}/rev*_flags.json")):
    r=int(re.search(r"rev(\d+)_flags",f)[1]); L=json.load(open(f)); L=L if isinstance(L,list) else L.get("flags") or L.get("entries") or list(L.values())[0]
    for x in L: F.append(dict(rev=r,page=int(x["page"]),index=int(x["index"]),rkind=x.get("kind"),confidence=float(x.get("confidence",0)),why=x.get("why","")))
F=pd.DataFrame(F).drop_duplicates(["page","index"]); M=K.merge(F,on=["page","index"],how="left"); M["flagged"]=M.confidence.notna(); done=set(F.page//1)
M.to_csv(f"merged_{tag}.csv",index=False); print("flag entries",len(F),"reviewers",sorted(F.rev.unique())); c="control" if "control" in M else "test"; t=M[c].astype(str).isin(["yes","1","True"])
P=json.load(open(f"zoom_{tag}/pages.json")) if glob.glob(f"zoom_{tag}/pages.json") else None
seen=M[M.page.isin(done|set(range(min(done),max(done)+1)))]
for r in sorted(F.rev.unique()): p=F[F.rev==r].page; print("rev",r,"pages",p.min(),"-",p.max(),"n",len(p))
print("columns",list(K.columns)); print("controls",int(t.sum()),"flagged",int((t&M.flagged).sum())); print("real",int((~t).sum()),"flagged",int((~t&M.flagged).sum()))
if "kind" in M: print(M[t].groupby("kind").flagged.agg(["sum","size"]).to_string())
R=M[~t&M.flagged].sort_values("confidence",ascending=False); R.to_csv(f"flags_{tag}.csv",index=False)
