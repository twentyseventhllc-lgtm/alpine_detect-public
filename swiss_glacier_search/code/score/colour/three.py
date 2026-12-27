import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/sonde",S+"/search"]; sys.dont_write_bytecode=True
from see import *
# 1. dark shape in the rubble: band values against the ground around it
f="kry-2025-09-18t10160000"; E,N=2657858.0,1158018.1; d=fastread.read(K[f]["nrgb"],E-6,N-6,E+6,N+6,conns=6); a=d["img"].astype(np.float32); r=d["res"]; H,W=a.shape[:2]; yy,xx=np.mgrid[0:H,0:W]; e=d["E0"]+(xx+.5)*r; n=d["N1"]-(yy+.5)*r; g=np.median(a.reshape(-1,4),0); vis=a[...,1:3].mean(2)/g[1:3].mean(); m=(vis<.6)&(np.hypot(e-E,n-N)<1.3); cc,lb=cv2.connectedComponents(cv2.erode(m.astype(np.uint8),np.ones((3,3)))); k=np.bincount(lb[lb>0]).argmax(); q=np.median(a[lb==k],0)/g; print("dark shape: NIR,R,G,B against the ground",q.round(2),"pixels",int((lb==k).sum()))
D=fastread.read(K[f]["nrgb"],E+3,N-12,E+12,N-3,conns=6); b=D["img"].astype(np.float32); v=b[...,1:3].mean(2)/g[1:3].mean(); s=v<.25; print("black shadow close by: NIR,R,G,B against the ground",(np.median(b[s],0)/g).round(2),int(s.sum()))
# 2. red and white thing: same place in all years
E,N=2608929.8,1138910.6; P=[]
for y in ("2018","2019","2020","2021","2022","2023","2024","2025","2026"):
    for k in [k for k in K if k.startswith("kry-"+y) and K[k]["rgb"]]:
        try: d=fastread.read(K[k]["rgb"],E-6,N-6,E+6,N+6,conns=4)
        except Exception: continue
        if d["valid"].mean()<.6: continue
        P.append(tile(d,E,N,11,300,k[4:20]+f" {d['res']*100:.0f}cm",cross=True))
print(len(P),"photos"); 
if P:
    while len(P)%5: P.append(np.full_like(P[0],255))
    cv2.imwrite(S+"/search/score/colour/look/redwhite_years.jpg",np.vstack([np.hstack(P[i:i+5]) for i in range(0,len(P),5)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
