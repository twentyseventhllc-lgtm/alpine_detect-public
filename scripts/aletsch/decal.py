import numpy as np, json
from alpdet.flow import aletsch as L, aletsch_suivi as S
from alpdet.flow.aletsch_sat import sat
from alpdet.flow.track import track
Z=sat(); u=np.array([44.,-121.]); u/=np.hypot(*u); w=np.array([-u[1],u[0]]); D=np.arange(0,601,50.)
print("satellite au point 2012 et vers le centre : vitesse, écart-type x/y, n"); print([(int(d),round(float(L.at(np.hypot(Z['u'],Z['v']),*(L.X2012+d*w)))),round(float(L.at(Z['sx'],*(L.X2012+d*w)))),round(float(L.at(Z['sy'],*(L.X2012+d*w)))),round(float(L.at(Z['n'],*(L.X2012+d*w))))) for d in D[:7]])
for nom,F in (("modèle seul",S.champ("retenu")),("modèle + direction satellite",S.champ_sat(vitesse=False)),("modèle + direction et vitesse satellite",S.champ_sat())):
    r=S.remonte(F,e=L.X2012[0]+D*w[0],n=L.X2012[1]+D*w[1]); print("\n"+nom)
    for i,d in enumerate(D): q=S.resume(r,i); print(f"+{d:3.0f} m : fin {q['fin']:.0f} E {q['E']:.0f} N {q['N']:.0f} alt {q['z']:.0f} sous surf. {q['dts']:.0f} m, écart article {q['dist']:.0f} (long {q['le_long']:+.0f} trav {q['travers']:+.0f}), long {q['longueur']/1000:.1f} km, prof max {q['prof_max']:.0f} en {q['an_prof_max']:.0f}")
# aller-retour
F=S.champ("retenu"); b=S.remonte(F,e=L.X2012[0]+300*w[0],n=L.X2012[1]+300*w[1],t1=1950.); a=track(F,b["E"][-1],b["N"][-1],b["prof"][-1],1950.,L.T1-.02); print("\naller-retour 1950-2012 depuis +300 m : écart",np.hypot(a["E"]-L.X2012[0]-300*w[0],a["N"]-L.X2012[1]-300*w[1]),a["t"],a["sorti"])
