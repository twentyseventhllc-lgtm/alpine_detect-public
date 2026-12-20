import numpy as np, pandas as pd
from concurrent.futures import ProcessPoolExecutor
from alpdet.flow import aletsch as L, aletsch_suivi as S, aletsch_masse as M
from alpdet.flow.masse import conserve
from alpdet.flow.incertain import facteur, devie
def tour(U,k): b,d=(U[0]+1j*U[1])*k,(U[2]+1j*U[3])*k; return np.stack([b.real,b.imag,d.real,d.imag])
def un(g):
    d=pd.read_csv("work/aletsch/ensemble.csv") if g==1 else None
    q0=S.resume(S.remonte(devie(S.champ("retenu"),g)))                                          # contrôle : même tirage qu'avant le rangement du code
    z=np.load(S.DIR/"champ_retenu.npz"); t=z["t"]; s=z["s"].astype(float); H=z["H"].astype(float); k=facteur(s[4],H[4],L.DX,g); O=[]
    for i in range(len(t)):
        a,b=max(i-1,0),min(i+1,len(t)-1); ds=(s[b]-s[a])/(t[b]-t[a]); r=np.mean([L.balance(s[i],y) for y in np.arange(max(t[i]-10,1927),min(t[i]+10,2012)+.1)],0)-ds; U,_=conserve(H[i],tour(z["U"][i].astype(float),k),r,L.DX); O.append((t[i],s[i],H[i],U))
    q=S.resume(S.remonte(M.champ(O))); return dict(graine=g,avant=q0["dist"],**q)
if __name__=="__main__":
    with ProcessPoolExecutor(13) as ex: d=pd.DataFrame(list(ex.map(un,range(1,201))))
    e=pd.read_csv("work/aletsch/ensemble.csv").query("graine>0"); print("mêmes tirages qu'avant :",np.allclose(d.avant,e.dist.values,atol=1))
    d.to_csv("work/aletsch/ensemble_conserve.csv",index=False)
    for n,x in (("sans conservation",d.avant),("erreur puis conservation",d.dist)): print(f"{n:28s} écart p10/50/90",np.percentile(x,[10,50,90]).round(0),"< 1 km",(x<1000).mean().round(2),"< 1,5 km",(x<1500).mean().round(2),"< 2 km",(x<2000).mean().round(2))
    print("dans la glace en 1926",(d.fin<1929).mean(),"bassin Aletschfirn",((d.N<1150300)&(d.E<2645500)).mean(),"profondeur en 1926 médiane",d.dts.median().round(0))
