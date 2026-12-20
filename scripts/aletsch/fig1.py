import numpy as np, sys
from PIL import Image
from scipy import ndimage as ndi
from skimage.morphology import disk
sys.path.insert(0,"."); from alpdet.flow import aletsch as L
import subprocess
S="/private/tmp/claude-501/s/036334935782/scratchpad/ale/"; subprocess.run(["pdftoppm","-r","400","-f","2","-l","2","-png",S+"jouvet2011.pdf",S+"pg"],check=True)
a=np.array(Image.open(S+"pg-02.png").convert("L")).astype(int); f=400/220*1819/1623; print(a.shape,f)
x0,y0,x1,y1=int(180*f),int(320*f),int(760*f),int(1075*f); w=a[y0:y1,x0:x1]; k=w<70; o=ndi.binary_opening(k,disk(9)); l,n=ndi.label(o); C=[(ndi.center_of_mass(l==i),int((l==i).sum())) for i in range(1,n+1)]; print([(round(c[1]/f+180*1),round(c[0]/f+320),s) for c,s in C])
# échelle : barre 0-5 km (trait épais)
b=a[int(1035*f):int(1050*f),int(535*f):int(735*f)]<110; r=np.argmax(b.sum(1)); c=np.nonzero(b[r])[0]; print("barre px",c.min(),c.max()); ppk=(c.max()-c.min())/5
g=ndi.uniform_filter(((w>120)&(w<245)).astype(float),9)>.5                      # gris = glace
G=L.base(); zo=50/1000*ppk; best=None
for sc in np.linspace(.97,1.03,7):
    m=ndi.zoom((G["m17"]|G["m73"]).astype(float),zo*sc,order=1)>.5; F=np.fft.rfft2; sh=(g.shape[0]+m.shape[0],g.shape[1]+m.shape[1]); cc=np.fft.irfft2(F(g.astype(float)-.3,sh)*np.conj(F(m.astype(float),sh)),sh); i=np.unravel_index(cc.argmax(),cc.shape); i=[q if q<z-mm else q-z for q,z,mm in zip(i,sh,m.shape)]
    if best is None or cc.max()/m.sum()>best[0]: best=(cc.max()/m.sum(),sc,i)
    print(round(sc,3),round(cc.max()/m.sum(),4),i)
_,sc,(r0,c0)=best; p=zo*sc/50                                                   # px par m
P=[]
for (r,c),s in C:
    if 450<s<3000 and c/f+180>560: P.append((L.E0+(c-c0)/p,L.N1-(r-r0)/p))
P=sorted(P,key=lambda q:-q[1]); s17=G["s17"]
for e,n in P: print(round(e),round(n),"surface 2017",round(float(L.at(s17,e,n))),"épaisseur",round(float(L.at(G["H17"],e,n))),"lit",round(float(L.at(G["bed"],e,n))))
im=np.stack([w]*3,-1).astype("uint8"); m=ndi.zoom(G["m17"].astype(float),zo*sc,order=1)>.5; ed=m^ndi.binary_erosion(m,iterations=2); rr,cc=np.nonzero(ed); ok=(rr+r0>=0)&(rr+r0<w.shape[0])&(cc+c0>=0)&(cc+c0<w.shape[1]); im[rr[ok]+r0,cc[ok]+c0]=(255,0,0); Image.fromarray(im).save(S+"fig1cal.png")
