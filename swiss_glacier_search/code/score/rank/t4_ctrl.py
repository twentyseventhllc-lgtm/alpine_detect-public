"""t4_ctrl.py: test sheet, half painted half real, to see whether a painted tile differs from a real one by the drawing"""
from draw import *; from fetch import get; from load_painted import get as pget
A=pd.read_pickle(O+"pranked.pkl"); X=pd.read_pickle(O+"ranked.pkl"); a=A[A.ok].drop_duplicates("id").sample(20,random_state=1); x=X[(X["rank"]<1500)&~X.known].sample(20,random_state=1); T=[(tile(pget(r.id,r.v),r.E,r.N,"P %s %s %s"%(r.kind,r.clothing,r.surface)),) for r in a.itertuples()]+[(tile(get(r.flight,r.Eb,r.Nb),r.E,r.N,f"R {r.zone} {r.rank_ if hasattr(r,'rank_') else ''}"),) for r in x.itertuples()]
sheet([t[0] for t in T],O+"look/t4.jpg")
