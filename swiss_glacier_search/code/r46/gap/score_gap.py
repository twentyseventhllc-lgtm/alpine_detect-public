"""score_gap.py: flags of the four reviewers against the private key -> flags.csv"""
import json,glob,pandas as pd
K=pd.read_csv("key_private.csv"); F=[]
for f in sorted(glob.glob("z/rev?_flags.json")):
    for x in json.load(open(f)): F.append(dict(page=int(x["page"]),index=int(x["index"]),rkind=x.get("kind"),confidence=float(x.get("confidence",0)),why=x.get("why"),rev=int(f.split("rev")[1][0])))
F=pd.DataFrame(F).sort_values("confidence").drop_duplicates(["page","index"],keep="last"); D=K.merge(F,on=["page","index"],how="left"); D["flagged"]=D.confidence.notna(); t=D[D.test==1]; print("tests",len(t),"flagged",int(t.flagged.sum())); print(t.groupby("kind").flagged.agg(["sum","size"]).T.to_string()); print("missed:",t[~t.flagged][["page","index","kind","clothing","light"]].values.tolist())
r=D[(D.test==0)&D.flagged].sort_values("confidence",ascending=False); print("real",int((D.test==0).sum()),"flagged",len(r),r.rkind.value_counts().to_dict()); V=pd.read_csv("../check/verdicts.csv").set_index("k"); r["checker"]=[V.numbers.get(k) if "numbers" in V else "" for k in r.k]; r["size"]=[V["size"].get(k) for k in r.k]; r["other_years"]=[str(V.other_years.get(k))[:90] for k in r.k]; r["zone"]=[V.zone.get(k) for k in r.k]; r.to_csv("flags.csv",index=False); D.to_csv("merged.csv",index=False)
print(r[["page","index","k","E","N","flight","rkind","confidence","why","size","zone"]].round({"E":1,"N":1}).head(70).to_string(max_colwidth=75))
