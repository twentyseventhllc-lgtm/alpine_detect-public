import numpy as np
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as ndi
from alpdet.flow import data as D, stakes2004 as S
from alpdet.flow.emerge import SHIFT
from alpdet.flow.history import FILE
from alpdet.flow.masse import conserve
from alpdet.flow.solver import surface
from alpdet.flow.track import balance
def champs(i,beta):
    z=np.load(FILE); t=z["t"]; s=z["s"].astype(float); H=z["H"].astype(float); O=[]
    for j in range(4):
        a,c=(j,j+1); r=np.mean([balance(s[j],y,SHIFT[i]) for y in np.linspace(t[a],t[c],7)],0)-(s[c]-s[a])/(t[c]-t[a])+beta*(s[j]-2900)/1000; U,_=conserve(H[j],z["U"][i,j].astype(float),r,D.DX); O.append((t[j],s[j],H[j],U))
    return O
def ev(a):
    i,b=a; O=champs(i,b); R=[]
    for p,ta in (("2017-2020",2019.15),("2020-2023",2022.15)):
        V=D.speeds(p); o=V["u"]+1j*V["v"]; w=(ta-O[2][0])/(O[3][0]-O[2][0]); u,v=surface((1-w)*O[2][3]+w*O[3][3]); m=u+1j*v; k=np.isfinite(o)&(np.abs(o)>3)&(ndi.distance_transform_edt(O[3][2]>0)*50>150)&(O[3][2]>30); R+=[np.sqrt(np.mean(np.abs(m[k]-o[k])**2)),np.median(np.abs(m[k])/np.abs(o[k]))]
    u,v=surface(O[1][3]); ij=[(D.N1-S.NO)/D.DX-.5,(S.E-D.E0)/D.DX-.5]; m=ndi.map_coordinates(u,ij,order=1)+1j*ndi.map_coordinates(v,ij,order=1); o=S.U+1j*S.V; an=np.degrees(np.angle(m/o)); R+=[np.median(np.abs(an[:15])),np.sqrt(np.mean((np.abs(m)-np.abs(o))[:15]**2)),np.abs(m[-1])]
    return a,R
if __name__=="__main__":
    B=np.arange(-6,1.01,.5); J=[(i,b) for i in range(4) for b in B]
    with ProcessPoolExecutor(13) as ex: R=dict(ex.map(ev,J))
    for i in range(4):
        b=min(B,key=lambda b:R[i,b][0]); print(f"scén {i} : meilleur bêta {b:+.1f} m/an par 1000 m (réglé sur 2017-2020 seulement)")
        for x in sorted({b,0.}): r=R[i,x]; print(f"   bêta {x:+.1f} | 2017-20 erreur {r[0]:.1f} m/an, vitesse x{r[1]:.2f} | 2020-23 {r[2]:.1f}, x{r[3]:.2f} | balises 2003-04 JAMAIS UTILISÉES : direction {r[4]:.1f}°, erreur {r[5]:.1f} m/an, Grenz {r[6]:.0f} (mesuré 207)")
    print("rappel modèle d'origine : 2017-20 erreur 2.7-3.3 ; balises direction 2.9-4.0°, erreur 4.0-6.7 m/an")
