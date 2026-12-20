import numpy as np, json
from PIL import Image
from scipy import ndimage as ndi
S="/private/tmp/claude-501/s/036334935782/scratchpad/ale/"; b=np.array(Image.open(S+"im-000.png").convert("L"))<128
X=lambda i:1940+(i-577.5)*10/181.8; Za=lambda r:3250-(r-46.5)*125/112.67; Vb=lambda r:200-(r-1325.5)*50/117.17; Pc=lambda r:10-(r-1916.5)*5/244.5
A=b[14:1160].copy(); A[60-14+0:310,1265:1760]=0
R=dict(t=[],surface=[],traj=[],lit=[],v=[],pos=[])
def suit(prev,g,tol): 
    g=[x for x in g if prev is None or abs(x-prev)<tol]; return (min(g,key=lambda x:abs(x-prev)) if prev is not None else g[0]) if g else None
# dans chaque colonne : amas ; on suit les 3 courbes depuis 2005 vers les deux côtés, avec un bouchage des tirets en x
def amas(M,i,h): c=M[:,max(i-h,327):min(i+h+1,1883)].any(1); l,n=ndi.label(c); return [ndi.center_of_mass(l==j)[0] for j in range(1,n+1)],c
cols=list(range(332,1882,2)); i0=min(cols,key=lambda i:abs(X(i)-1970)); st=dict(surface=2800,traj=2577,lit=2272); ir=lambda z:46.5+(3250-z)*112.67/125-14
out={i:{} for i in cols}
for sens in (1,-1):
    cur={k:ir(v) for k,v in st.items()}; miss=dict.fromkeys(cur,0)
    for i in (c for c in cols[::sens] if (c-i0)*sens>=0):
        g,_=amas(A,i,1)
        for k in cur:
            m=suit(cur[k],g,14+3*miss[k] if k!="lit" else 25)
            if m is None: miss[k]=min(miss[k]+1,8); continue
            cur[k]=m; miss[k]=0; out[i][k]=Za(m+14)
for i in cols:
    R["t"].append(X(i)); [R[k].append(out[i].get(k,np.nan)) for k in ("surface","traj","lit")]
    for k,(y0,y1),f in (("v",(1222,1784),Vb),("pos",(1832,2394),Pc)):
        c=b[y0:y1,i]; l,n=ndi.label(c); R[k].append(f(ndi.center_of_mass(l==1+np.argmax(ndi.sum(c,l,range(1,n+1))))[0]+y0) if n and i<1878 and i>338 else np.nan)
t=np.array(R["t"]); Q={}
for k in ("surface","traj","lit","v","pos"):
    v=np.array(R[k],float); m=np.isfinite(v); w=np.interp(t,t[m],v[m]); Q[k]=ndi.gaussian_filter1d(ndi.median_filter(w,9),3 if k!="v" else 1)
an=np.arange(1927,2012.1,1); J=json.load(open("work/aletsch/papier_figs.json")); J.pop("courbes",None); J["an"]=an.tolist()
for k in Q: J[k]=np.interp(an,t,Q[k]).round(2).tolist()
json.dump(J,open("work/aletsch/papier_figs.json","w"))
for T in (1927,1930,1935,1940,1950,1960,1970,1980,1985,1990,1995,2000,2005,2010,2012): print(T,{k:round(float(np.interp(T,an,J[k])),2) for k in Q})
print("prof max",max(np.array(J["surface"])-np.array(J["traj"])),an[np.argmax(np.array(J["surface"])-np.array(J["traj"]))],"vitesse moyenne",np.mean(J["v"]))
