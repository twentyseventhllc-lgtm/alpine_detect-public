"""filt1.py: first look at how the infrared spots split up: plants, sunlit gaps in shade, single things on ice"""
import pandas as pd,numpy as np
from scipy.spatial import cKDTree
O="/data/glacier_work/search/out/"
def load(y="2025"):
    D=pd.read_csv(O+f"nirsweep_{y}.csv",low_memory=False)
    for c in D.columns[:-1]: D[c]=pd.to_numeric(D[c],errors="coerce")
    D=D.dropna(subset=["E","N","NIR","R","G"]).drop_duplicates(["E","N","flight"]).reset_index(drop=True); D=D[(D.NIR<50)&(D.R>0.02)].reset_index(drop=True)
    D["nr"]=D.NIR/D.R; D["gr"]=D.G/D.R; D["br"]=D.B/D.R; D["vis"]=(D.R+D.G)/2; D["plant"]=(D.nr>2.0)&(D.gr>1.0)
    q=(D.nir_r>=1.5)&(D.area>=.12); T=cKDTree(D.loc[q,["E","N"]].values); D["n15"]=[len(z)-1 for z in T.query_ball_point(D[["E","N"]].values,15.)]; D["n40"]=[len(z)-1 for z in T.query_ball_point(D[["E","N"]].values,40.)]
    return D
if __name__=="__main__":
    D=load(); print(len(D),"spots; plant-like",int(D.plant.sum()))
    for a,r in ((.2,1.6),(.2,1.7),(.2,1.8),(.3,1.7),(.3,1.8),(.2,2.0)):
        s=D[(D.area>=a)&(D.nir_r>=r)]; print(f"area>={a} ratio>={r}: {len(s)}; not plant {int((~s.plant).sum())}; and at most 4 others within 15 m {int((~s.plant&(s.n15<=4)).sum())}; and at most 2 {int((~s.plant&(s.n15<=2)).sum())}; vis<1.6 {int((~s.plant&(s.n15<=4)&(s.vis<1.6)).sum())}")
    s=D[(D.area>=.2)&(D.nir_r>=1.7)]; print("spots of that kind per flight:"); print(s.groupby("flight").agg(n=("E","size"),plant=("plant","mean"),iso=("n15",lambda z:(z<=4).mean())).sort_values("n",ascending=False).round(2).head(40).to_string())
