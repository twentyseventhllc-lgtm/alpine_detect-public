import numpy as np
from scipy import ndimage as ndi
from alpdet.flow import aletsch as L, aletsch_suivi as S
from alpdet.flow.aletsch_sat import sat
z=np.load(S.DIR/"champ_retenu.npz"); t=z["t"]; XX,YY=np.meshgrid(L.X,L.Y); Z=sat(); G=L.base()
for i in (2,8):
    U=z["U"][i].astype(float); H=z["H"][i].astype(float); s=z["s"][i].astype(float); b0=max(i-1,0); b1=min(i+1,len(t)-1); ds=(z["s"][b1].astype(float)-z["s"][b0])/(t[b1]-t[b0]); ys=np.arange(max(t[i]-10,1927),min(t[i]+10,2012)+.1); r=np.mean([L.balance(s,y) for y in ys],0)-ds
    B=(YY<1150600)&(XX<2645300)&(YY>1143500)&(H>5); lab,_=ndi.label(B); B=lab==np.argmax(np.bincount(lab[B])); qx=H*(U[0]+.8*U[2]); print(f"\n{t[i]}  E | flux modele, satellite(x.8, 2011-19), requis (Mm3/an) | largeur m, H moyen, v modele, v sat, pente %")
    for E in range(2638000,2645500,500):
        c=int((E-L.E0)/50); k=B[:,c]; 
        if not k.any(): continue
        w=ds*0; req=r[B&(XX<E)].sum()*2500/1e6; sx=np.where(np.isfinite(Z["u"][:,c]),Z["u"][:,c],0); sl=-(s[:,min(c+6,L.NX-1)]-s[:,c-6])/600; g=H[:,c]>100
        print(E,"|",round((qx[k,c]*50).sum()/1e6,1),round((H[k,c]*sx[k]*.8*50).sum()/1e6,1),round(req,1),"|",k.sum()*50,round(H[k,c].mean()),round(np.abs(U[0]+U[2])[k&g,c].mean()) if (k&g).any() else None,round(np.abs(sx)[k&g].mean()) if (k&g).any() else None,round(100*sl[k&g].mean(),1) if (k&g).any() else None)
# carte grossiere de la zone folle en 2012.5
U=z["U"][8].astype(float); H=z["H"][8].astype(float); s=z["s"][8].astype(float); v=np.hypot(U[0]+U[2],U[1]+U[3]); o=np.hypot(Z["u"],Z["v"])
for nom,a in (("v modele",v),("v sat",np.nan_to_num(o)),("H",H),("surface",s),("m17",G["m17"]*1.)):
    print("\n"+nom,"colonnes E 2638.0 .. 2642.0 pas 250 m, lignes N 1149.5 .. 1146.5 pas 250 m")
    for N in range(1149500,1146400,-250): print(N//1,*["%5d"%round(float(L.at(a,E,N))) for E in range(2638000,2642001,250)])
