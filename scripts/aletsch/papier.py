"""Relevé au pixel des figures 2 et 3 de Jouvet et Funk 2014 : trajet (E, N), surface, lit, altitude, vitesse par année."""
import numpy as np, json
from PIL import Image
from scipy import ndimage as ndi
from skimage.graph import route_through_array
from skimage.morphology import disk
S="/private/tmp/claude-501/s/036334935782/scratchpad/ale/"
a=np.array(Image.open(S+"im-001.png").convert("L")); k=a<60
o=ndi.binary_opening(k,disk(11)); l,n=ndi.label(o); C=[(ndi.center_of_mass(l==i),int((l==i).sum())) for i in range(1,n+1)]; print([(round(c[1]),round(c[0]),s) for c,s in C])
pts=[(438*3307/2576*0+p[1],p[0]) for p,s in C]
app=dict({1926:(440,498),1930:(553,565),1940:(799,605),1950:(985,515),1960:(1181,420),1970:(1423,314),1980:(1594,272),1990:(1850,415),2000:(2048,728),2010:(2174,940),2012:(2182,966)}); f=3307/2576; Dt={}
for y,(x,r) in app.items():
    d=[(np.hypot(c[1]-x*f,c[0]-r*f),c) for c,s in C]; m=min(d); Dt[y]=(m[1][1],m[1][0]) if m[0]<25 else (x*f,r*f); print(y,"écart",round(m[0],1))
# échelle : points 1926 et 2012 connus
E0,N0,E1,N1=639859,148592,648218,146353; gx=(E1-E0)/(Dt[2012][0]-Dt[1926][0]); gy=(N1-N0)/(Dt[2012][1]-Dt[1926][1]); print("m/px",gx,gy)
toE=lambda x:2e6+E0+(x-Dt[1926][0])*gx; toN=lambda r:1e6+N0+(r-Dt[1926][1])*gy
# contrôle par le quadrillage kilométrique
col=(a<110).mean(0); cand=[i for i in range(len(col)) if col[i]>.75]; row=(a<110).mean(1); cr=[i for i in range(len(row)) if row[i]>.7]; print("quadrillage E",[round(toE(i)) for i in cand],"N",[round(toN(i)) for i in cr])
t=ndi.binary_opening(k,disk(2)); cost=np.where(t,1.0,400.0); y=sorted(Dt); path=[]; 
for u,v in zip(y[:-1],y[1:]):
    p,_=route_through_array(cost,(int(Dt[u][1]),int(Dt[u][0])),(int(Dt[v][1]),int(Dt[v][0])),fully_connected=True,geometric=True); path+=p
path=ndi.gaussian_filter1d(np.array(path,float),6,axis=0,mode="nearest"); PE,PN=toE(path[:,1]),toN(path[:,0]); sl=np.r_[0,np.cumsum(np.hypot(np.diff(PE),np.diff(PN)))]; print("longueur",sl[-1])
b=np.array(Image.open(S+"im-000.png").convert("L"))<128
X=lambda i:1940+(i-577.5)*10/181.8; Za=lambda r:3250-(r-46.5)*250/((1060.5-46.5)/4.5/1)*1.0
# graduations a : 3250 à 46.5, pas de 125 m -> 112.67 px
Za=lambda r:3250-(r-46.5)*125/112.67; Vb=lambda r:200-(r-1325.5)*50/117.17; Pc=lambda r:10-(r-1916.5)*5/244.5
res=[]
for i in range(332,1884):
    c=b[5:1170,max(i-9,327):min(i+10,1883)].any(1).copy()
    if 1265<i<1760: c[60:310]=0
    c[:2]=0; l,n=ndi.label(c); g=[ndi.center_of_mass(l==j)[0]+5 for j in range(1,n+1)]
    d=b[1213:1792,i]; q=b[1823:2402,i]; res.append((X(i),[Za(r) for r in g],Vb(np.nonzero(d)[0].mean()+1213) if d.any() else np.nan,Pc(np.nonzero(q)[0].mean()+1823) if q.any() else np.nan))
for T in (1927,1930,1940,1950,1960,1970,1980,1990,2000,2010,2012):
    r=min(res,key=lambda r:abs(r[0]-T)); print(T,[round(v) for v in r[1]],round(r[2]),round(r[3],2), "point",T in Dt and (round(toE(Dt[T][0])),round(toN(Dt[T][1]))))
json.dump(dict(points={str(k):(toE(v[0]),toN(v[1])) for k,v in Dt.items()},E=PE[::10].tolist(),N=PN[::10].tolist(),s=sl[::10].tolist(),courbes=[(float(r[0]),[float(v) for v in r[1]],float(r[2]),float(r[3])) for r in res]),open("work/aletsch/papier_figs.json","w"))
