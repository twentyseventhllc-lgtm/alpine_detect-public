import json, numpy as np
from alpdet.flow import aletsch as L, aletsch_suivi as S
from alpdet.flow.aletsch_sat import sat
J=json.load(open(L.ROOT/"work/aletsch/papier_figs.json")); an=np.array(J["an"],float); PE,PN,s_=(np.array(J[k],float) for k in ("E","N","s")); print("s",s_[:3],s_[-3:],"pos",J["pos"][:3],J["pos"][-3:])
P={int(y):p for y,p in J["points"].items()}
# position de l'article chaque année : abscisse interpolée entre les points datés, le long du tracé numérisé
ya=np.array(sorted(P)); sa=np.array([s_[np.hypot(PE-P[y][0],PN-P[y][1]).argmin()] for y in ya]); print("abscisse des points datés",dict(zip(ya.tolist(),sa.round(0).tolist())))
if sa[0]>sa[-1]: s_=s_[::-1]; 
pos=np.array(J["pos"])*1000. 
def art(y):
    q=np.interp(y,an,pos); k=np.argsort(s_); tot=np.interp(sa,ya*0+sa,sa); ss=np.interp(q,[pos[0],pos[-1]],[sa.min(),sa.max()]) ; ss=np.interp(y,ya,sa)  # par les points datés (plus sûr)
    return np.interp(ss,s_[k],PE[k]),np.interp(ss,s_[k],PN[k])
F=S.champ("retenu"); Z=sat()
print("\nan | z article, prof, H article | H nous | v article (3 sources) | v nous au même point+prof, surface nous | sat v | angle nous-article | angle sat-article")
R=[]
for y in range(2010,1928,-5):
    e,n=art(y); e1,n1=art(y+2.0 if y<2010 else 2012); e0,n0=art(y-2.0); T=(2012 if y>=2010 else y+2.)-(y-2.); d=complex(e1-e0,n1-n0)/T
    sp,zp,lp=(np.interp(y,an,J[k]) for k in ("surface","traj","lit")); dep=sp-zp; q=F.at(np.array([e]),np.array([n]),y+.5)[:,0]; H=q[1]; ze=np.clip(1-dep/(sp-lp),0,1)
    us=complex(q[2]+q[4],q[3]+q[5]); ud=1-(1-ze)**4; u=complex(q[2]+q[4]*ud,q[3]+q[5]*ud); o=complex(float(L.at(Z["u"],e,n)),float(L.at(Z["v"],e,n)))
    ang=lambda a,b: np.degrees(np.angle(a/b)); R.append((y,abs(d),np.interp(y,an,J["v"]),abs(u)))
    print(y,"| E",round(e),"N",round(n),"| z",round(zp),"prof",round(dep),"H",round(sp-lp),"| H nous",round(H),"s nous",round(q[0]),"art",round(sp),"| v art",round(abs(d)),"fig3b",round(np.interp(y,an,J["v"])),"| nous",round(abs(u)),"surf",round(abs(us)),"| sat",round(abs(o)),"| angle",round(ang(u,d),1),"sat",round(ang(o,d),1) if np.isfinite(o.real) else None)
print("\nRedémarrage depuis la position de l'article à chaque date (profondeur relative de l'article)")
for y in (2012,2005,2000,1995,1990,1985,1980,1975,1970,1965,1960,1955,1950,1940,1930):
    e,n=art(y); sp,zp,lp=(np.interp(y,an,J[k]) for k in ("surface","traj","lit")); H=float(F.at(np.array([e]),np.array([n]),y+.49)[1,0])
    for nom,dep in (("zeta",(sp-zp)/(sp-lp)*H),("prof",sp-zp)):
        r=S.remonte(F,e=e,n=n,prof=float(dep),t0=y+.49); q=S.resume(r); print(y,nom,"prof dép",round(float(dep)),"-> fin",round(q["fin"],1),"E",round(q["E"]),"N",round(q["N"]),"écart",round(q["dist"]),"dts",round(q["dts"]))
