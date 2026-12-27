"""mk25.py NUMBER: the cut of the two 2025 lists (final46.py of round r46, output folder r25), then takes out what the first 2025 round explained in detail and people marked by hand (all known already), and numbers the tiles again.
Writes final_private.pkl, key_private.csv, dropped_known.csv in search/r25"""
import os,sys; S="/data/glacier_work"; O=S+"/search/r25/"; os.environ["R46_OUT"]=O; NUM=sys.argv[1]
sys.path.insert(0,S+"/search/r46/"); sys.argv=["final46.py","write","2025:"+NUM]
import final46 as f; import pandas as pd,numpy as np; from scipy.spatial import cKDTree
f.NCTRL=240; f.main(True)
T=pd.read_pickle(f.FINAL); V=pd.read_csv(S+"/search/score/check/verdicts.csv"); V=V[V.looked_at.str.startswith("in detail")]
r=(T.control=="no").values; d=cKDTree(V[["E","N"]].values).query(T[["E","N"]].values)[0]; kn=T.known_as.fillna("").astype(str)
out=r&((d<2.)|kn.str.startswith("marked").values); print("tiles",len(T),"real",int(r.sum()),"taken out: explained before",int((r&(d<2.)).sum()),"marked people or gear",int((r&kn.str.startswith("marked").values).sum()),"together",int(out.sum()))
T[out].assign(d_first=d[out]).to_csv(O+"dropped_known.csv",index=False); T=T[~out].reset_index(drop=True); T["sheet"]=T.index//f.COLS; T["idx"]=T.index%f.COLS; T.to_pickle(f.FINAL)
o=T.rename(columns=dict(idx="index",s2="score"))[["sheet","index","E","N","flight","score","control","zone","found_by","area","kind","clothing","light","surface","true_area","year","file","list","colour_score","known_as","pid","pv"]].copy(); o[["E","N","area","true_area"]]=o[["E","N","area","true_area"]].round(2); o["score"]=o.score.round(3); o["colour_score"]=o.colour_score.round(3); o.to_csv(f.OUTD+"key_private.csv",index=False)
print("tiles now",len(T),"sheets",T.sheet.max()+1,"controls",int((T.control=="yes").sum()),"zone",T[T.control=="no"].zone.value_counts().to_dict())
