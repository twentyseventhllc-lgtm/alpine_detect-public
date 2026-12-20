"""Objets perdus de 1983 à 2021 au-dessus de 2900 m, déjà sortis au 7 sept. 2023 : où sont-ils, et dans la zone fouillée ? python -m alpdet.flow.cases_cover"""
import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from alpdet.flow import data as D
from alpdet.flow.cases import ride
from alpdet.flow.emerge import field, starts
from alpdet.flow.track import track, balance
from alpdet.zone import blocks
T=2023.68
def job(a):
    i,y=a; F=field(i); e,n=starts(F,y); z0=F.at(e,n,y)[0]; k=z0>2900; e,n,z0=e[k],n[k],z0[k]
    r=track(F,e,n,np.full(e.shape,20.),y,T); s=r["sorti"]; x,v=ride(F,r["E"][s],r["N"][s],r["t"][s],T); z=F.at(x,v,T)[0]; g=balance(z,T,0.)<0
    return pd.DataFrame(dict(sc=i,an=y,x=x,n=v,z=z,ts=r["t"][s]))[g], len(e)
if __name__=="__main__":
    J=[(i,y+.6) for i in range(4) for y in range(1983,2022,2)]
    with ProcessPoolExecutor(10) as ex: R=list(ex.map(job,J))
    Q=pd.concat([r[0] for r in R]); bl=np.array(list(blocks(4))); 
    Q["dans"]=[bool(((x>=bl[:,0])&(x<bl[:,0]+250)&(y>=bl[:,1])&(y<bl[:,1]+250)).any()) for x,y in zip(Q.x,Q.n)]
    print("objets deja sortis en sept 2023:",len(Q),"; dans les blocs fouilles, % par scenario:",(100*Q.groupby("sc").dans.mean()).round(1).tolist())
    Q["age"]=T-Q.ts
    for lo,hi in ((0,5),(5,15),(15,45)): d=Q[(Q.age>=lo)&(Q.age<hi)]; print("sortis depuis",lo,hi,"ans: n",len(d),"dans la zone %",(100*d.groupby("sc").dans.mean()).round(0).tolist())
    print("altitude des objets hors zone q10/50/90",Q[~Q.dans].z.quantile([.1,.5,.9]).round().tolist(),"dans zone",Q[Q.dans].z.quantile([.1,.5,.9]).round().tolist())
    Q.to_csv("outputs/cas_reels/deja_sortis_2023.csv",index=False,float_format="%.1f")
