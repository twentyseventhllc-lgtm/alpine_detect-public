"""c2_zoneC.py: what is left out: spots and things of zone C (more than 60 m from the ice of 2016-2020)"""
from things import *
import time; from icenow import on; t0=time.time(); D=spots(); c=~on(D.E,D.N,6); Z=D[c].reset_index(drop=True); g=join(Z.E.values,Z.N.values,Z.area.values*(Z.nir_r.values-1)); nr=Z.NIR/Z.R; gr=Z.G/Z.R; pl=(nr>2)&(gr>1); print("zone C spots",len(Z),"things",g.max()+1,"plant-like spots",int(pl.sum()),round(pl.mean()*100),"%",round(time.time()-t0,1),"s")
for a,r in ((.1,1.5),(.15,1.6),(.2,1.7),(.2,1.8)): print(f"  spots with area >= {a} and ratio >= {r}:",int(((Z.area>=a)&(Z.nir_r>=r)).sum()),"of these not plant-like",int(((Z.area>=a)&(Z.nir_r>=r)&~pl).sum()))
T=pd.DataFrame(dict(d=1),index=[0]); M=pd.read_csv(S+"/search/score/people/people.csv"); z=np.where(on(M.E,M.N,0),"A",np.where(on(M.E,M.N,6),"B","C")); print("marked people by zone:",pd.Series(z[M.kind=="person"]).value_counts().to_dict())
