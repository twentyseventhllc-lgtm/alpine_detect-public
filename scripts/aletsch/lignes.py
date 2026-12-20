import numpy as np, json
from scipy import ndimage as ndi
from alpdet.flow import aletsch as L, aletsch_suivi as S
from alpdet.flow.aletsch_sat import sat
Z=sat(); z=np.load(S.DIR/"champ_retenu.npz"); J=json.load(open("work/aletsch/papier_figs.json")); PE,PN=np.array(J["E"]),np.array(J["N"])
g=lambda a,w,s=1.0: ndi.gaussian_filter(np.nan_to_num(a)*w,s)/np.maximum(ndi.gaussian_filter(w,s),1e-3)
w=(np.isfinite(Z["u"])&(np.hypot(Z["u"],Z["v"])<400)&(Z["n"]>15)).astype(float); fu,fv=g(Z["u"],w),g(Z["v"],w)
def ligne(u,v,e,n,long=11000,ds=25):
    P=[(e,n)]
    for _ in range(int(long/ds)):
        def d(e,n): a,b=float(L.at(u,e,n)),float(L.at(v,e,n)); q=np.hypot(a,b); return (a/q,b/q,q) if q>1 else (0,0,0)
        a,b,q=d(e,n)
        if q==0: break
        a,b,q=d(e-ds/2*a,n-ds/2*b)
        if q==0: break
        e,n=e-ds*a,n-ds*b; P.append((e,n))
    return np.array(P)
def lat(P,x):      # nord de la ligne à l'est x, sur la partie firn (E < 2646000)
    k=np.nonzero(P[:,0]<=x)[0]; return round(P[k[0],1]) if len(k) else None
u=np.array([44.,-121.]); u/=np.hypot(*u); wv=np.array([-u[1],u[0]]); P=np.c_[PE,PN][::-1]
X=(2646500,2646000,2645500,2645000,2644500,2644000,2643500,2643000,2642500,2642000)
print("N de la ligne à E =",X); print("article        ",[lat(P,x) for x in X])
for d in (0,50,100,150,200,300,400,600):
    e,n=L.X2012[0]+d*wv[0],L.X2012[1]+d*wv[1]
    print("sat    +%3d m"%d,[lat(ligne(fu,fv,e,n),x) for x in X])
for i,t in ((-1,2012.5),(3,1980.7),(2,1957.7),(0,1926.2)):
    U=z["U"][i].astype(float)
    for d in (0,100,200,300,400):
        e,n=L.X2012[0]+d*wv[0],L.X2012[1]+d*wv[1]; print("modèle %d +%3d m"%(t,d),[lat(ligne(U[0]+U[2],U[1]+U[3],e,n),x) for x in X])
