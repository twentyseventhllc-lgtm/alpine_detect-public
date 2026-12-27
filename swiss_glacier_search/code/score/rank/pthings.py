"""pthings.py: the painted things that the search found, joined and measured with the same code as the real spots -> ptable.pkl (one line per painted thing; own=True) and pspots.pkl"""
from things import *
import time
P=S+"/search/score/paint/"
def build(D):
    """D = real spots (things.spots()). Neighbours outside the painted window come from the real table, inside the 14 x 14 m window from the scan of the painted window"""
    m=pd.read_csv(P+"painted.csv",low_memory=False); s=pd.read_csv(P+"spots.csv",low_memory=False); s=s[s.window=="painted"] if "window" in s else s[s.v>=0]; X=D[["E","N"]].values; K=cKDTree(X); A=[]; SP=[]; m=m[m.found&~m.surface.isin(["water","unclear"])]; G=dict(list(s.groupby(["id","v"])))
    for r in m.itertuples():
        w=G[(r.id,r.v)].reset_index(drop=True); g=join(w.E.values,w.N.values,w.area.values*(w.nir_r.values-1)) if len(w)>1 else np.zeros(len(w),int); w=w.assign(flight=r.flight); T=table(w,g); own=pd.Series(w.belongs_to_painted.astype(bool).values).groupby(g).any(); k=int((w.area*w.belongs_to_painted.astype(bool)).groupby(g).sum().idxmax())       # the thing that holds the largest part of the painted spots
        z=np.asarray(K.query_ball_point([r.E,r.N],52.),int); o=z[(abs(X[z,0]-r.E)>7)|(abs(X[z,1]-r.N)>7)] if len(z) else z
        XX=np.r_[w[["E","N"]].values,X[o]]; gg=np.r_[g,-1-np.arange(len(o))]; ar=np.r_[w.area.values,D.area.values[o]]; ni=np.r_[w.nir_r.values,D.nir_r.values[o]]; t=near(T.loc[[k]].copy(),XX,gg,ar,ni)
        t["id"]=r.id; t["v"]=r.v; t["pieces"]=int(own.sum()); A.append(t); q=w[g==k].assign(id=r.id,v=r.v); SP.append(q)
    A=ratios(pd.concat(A,ignore_index=True)); A=A.merge(m[["id","v","set","surface","light","kind","clothing","fading","wet","true_area","extent"]],on=["id","v"],how="left"); return A,pd.concat(SP,ignore_index=True)
if __name__=="__main__":
    t0=time.time(); A,SP=build(spots()); A.to_pickle(O+"ptable.pkl"); SP.to_pickle(O+"pspots.pkl"); print(len(A),"painted things found; with more than one piece",int((A.pieces>1).sum()),round(time.time()-t0,1),"s"); print(A.drop(columns=["flight","set","surface","light","kind","clothing","fading"]).describe(percentiles=[.05,.5,.95]).T.round(2).to_string())
