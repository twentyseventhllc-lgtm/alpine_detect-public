import numpy as np, json, sys
from concurrent.futures import ProcessPoolExecutor
from scipy import ndimage as ndi
from alpdet.flow import aletsch as L, aletsch_suivi as S, aletsch_masse as M, aletsch_cale as C
from alpdet.flow.track import Field
from alpdet.flow.incertain import devie
XX,YY=np.meshgrid(L.X,L.Y)
def fin(F,**k): return S.resume(S.remonte(F,**k))
def mix(nom,test):
    """correction seulement là où test(s) est vrai, fondu sur 150 m"""
    z=np.load(S.DIR/f"champ_{nom}.npz"); O,_=M.corrige(nom); P=[]
    for i,(t,s,H,U) in enumerate(O): w=ndi.gaussian_filter(test(s).astype(float),3); P.append((t,s,H,w*U+(1-w)*z["U"][i].astype(float)))
    return P
def job(a):
    n,k=a
    if k[0]=="corr": O,_=M.corrige(k[1],k[2],**k[3]); q=fin(M.champ(O,(lambda z,t,b=k[2]: L.balance(z,t,b))))
    if k[0]=="brut": q=fin(S.champ(k[1]))
    if k[0]=="haut": q=fin(M.champ(mix("retenu",lambda s:s>k[1])))
    if k[0]=="bas": q=fin(M.champ(mix("retenu",lambda s:s<=k[1])))
    if k[0]=="vit": O,_=M.corrige(); q=fin(M.champ([(t,s,H,U*(k[1] if t>1985 else 1)) for t,s,H,U in O]))
    if k[0]=="dir":                                   # direction corrigée, vitesse du modèle d'origine
        z=np.load(S.DIR/"champ_retenu.npz"); O,_=M.corrige(); P=[]
        for i,(t,s,H,U) in enumerate(O): V=z["U"][i].astype(float); a=U[0]+.8*U[2]+1j*(U[1]+.8*U[3]); b=V[0]+.8*V[2]+1j*(V[1]+.8*V[3]); f=np.exp(1j*np.angle(a*np.conj(b))); x,y=(V[0]+1j*V[1])*f,(V[2]+1j*V[3])*f; P.append((t,s,H,np.stack([x.real,x.imag,y.real,y.imag])))
        q=fin(M.champ(P))
    if k[0]=="alea": O,_=M.corrige(); q=fin(devie(M.champ(O),k[1]))
    if k[0]=="alea0": q=fin(devie(S.champ("retenu"),k[1]))
    return n,q
if __name__=="__main__":
    Jb=[(f"brut {c}",("brut",c)) for c in ("retenu","A80","A120","langue","article","surf-","surf+","lit+","lent","rapide")]
    Jc=[(f"corrigé {c}",("corr",c,0.,{})) for c in ("retenu","A80","A120","langue","article","surf-","surf+","lit+","lent","rapide")]
    Jd=[(f"corrigé bilan {b:+.1f}",("corr","retenu",b,{})) for b in (-.5,.5)]+[(f"corrigé lissage {w}",("corr","retenu",0.,dict(sw=w))) for w in (1.,4.,8.)]
    Je=[("correction seulement > 2900 m",("haut",2900)),("correction seulement > 2750 m",("haut",2750)),("correction seulement <= 2900 m",("bas",2900)),("directions corrigées, vitesses d'origine",("dir",)),("corrigé, langue ralentie x0,7 après 1985",("vit",.7)),("corrigé, langue ralentie x0,5 après 1985",("vit",.5))]
    with ProcessPoolExecutor(12) as ex:
        R=dict(ex.map(job,Jb+Jc+Jd+Je)); A=[q for _,q in ex.map(job,[(g,("alea",g)) for g in range(1,101)])]
    for n,q in R.items(): print(f"{n:44s} fin {q['fin']:.0f} E {q['E']:.0f} N {q['N']:.0f} écart {q['dist']:5.0f} (long {q['le_long']:+5.0f} travers {q['travers']:+5.0f}) sous surface {q['dts']:3.0f} prof max {q['prof_max']:.0f} long {q['longueur']/1000:.1f}")
    d=np.array([q["dist"] for q in A]); print("\ncorrigé + erreur mesurée, 100 tirages : écart p10/50/90",np.percentile(d,[10,50,90]).round(0),"< 1 km",(d<1000).mean(),"< 1,5 km",(d<1500).mean())
    json.dump(dict(cas=R,alea=A),open(S.DIR/"masse_essais.json","w"),indent=1)
    O,_=M.corrige(); z=np.load(S.DIR/"champ_retenu.npz"); print("\nvitesses (m/an) haut/bas/P3, mesuré 199/114/33,5")
    for i,(t,s,H,U) in enumerate(O): print(round(t),"origine",[round(C.v_at(z["U"][i].astype(float),*p[:2])) for p in (C.HAUT,C.BAS,C.P3)],"corrigé",[round(C.v_at(U,*p[:2])) for p in (C.HAUT,C.BAS,C.P3)])
    J=json.load(open(L.ROOT/"work/aletsch/papier_figs.json")); r=S.remonte(M.champ(O)); print("\nan | article | corrigé | écart | prof")
    for y,p in sorted(J["points"].items(),reverse=True):
        q=[float(np.interp(-min(int(y)+.5,2012.49),-r["t"],r[k][:,0])) for k in ("E","N","prof")]; print(y,np.round(p).tolist(),np.round(q[:2]).tolist(),round(np.hypot(q[0]-p[0],q[1]-p[1])),round(q[2]))
