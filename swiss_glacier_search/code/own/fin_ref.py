# natural things on the same photo: how often does orange with strong infrared sit right beside a dark, neutral, very infrared-bright patch?
import sys,os; os.environ["OMP_NUM_THREADS"]="1"; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,fastread; from nirsweep3 import K; from colscan import to_rgb; from icenow import on; from concurrent.futures import ThreadPoolExecutor
k="kry-2025-09-18t11020000"; rng=np.random.default_rng(3)
C=[(2654826.5,1155272.1,"ICE thing")]+[(2654616+i,1156060+j,"slope by the bivouac hut") for i in (-150,0,150) for j in (0,150,300)]+[(2655500+i,1154700+j,"moraine south") for i in (0,200) for j in (0,200)]+[(2654300+i,1155700+j,"rock spur") for i in (0,150) for j in (0,150)]
def rd(c):
    e,n,l=c
    try: d=fastread.read(K[k]["nrgb"],e-50,n-50,e+50,n+50,conns=2); return c,d
    except Exception as x: return c,None
with ThreadPoolExecutor(3) as x: Q=list(x.map(rd,C))
tot={}
for (e,n,l),d in Q:
    if d is None or d["valid"].mean()<.6: print(l,e,n,"no picture"); continue
    a=d["img"].astype(np.float32); t=to_rgb(d["img"],"NRGB").astype(np.float32); f=lambda z:cv2.GaussianBlur(z,(0,0),.6); g=np.float32([17458]),np.float32([.4517,.4850,.4336]) # the same ground (dirty ice) for all
    N=f(a[...,0])/g[0]; R,G,B=[f(t[...,i])/g[1][i] for i in range(3)]; org=(R/G>1.35)&(G/B>1.12)&(R>.6)&(N/R>1.3)&(N/R<1.9); drk=(N/R>2.3)&(N>1.2)&(G/B<1.08)&(R/G<1.12)&(R<1.1); veg=(N/R>1.9)&(G/R>1.0)&(G/B>1.1)&(N>.8)
    c,lb,st,ce=cv2.connectedComponentsWithStats(org.astype(np.uint8),connectivity=8); near=cv2.dilate(drk.astype(np.uint8),np.ones((9,9),np.uint8))>0; big=[i for i in range(1,c) if st[i,4]>=8]; both=[i for i in big if (near&(lb==i)).any()]
    s=tot.setdefault(l,[0,0,0,0,0.]); s[0]+=1; s[1]+=len(big); s[2]+=len(both); s[3]+=int(drk.sum()); s[4]+=veg.mean()
    if both: print("   both together:",l,[(round(e-50+ce[i][0]*.1,1),round(n+50-ce[i][1]*.1,1),round(st[i,4]*.01,2)) for i in both][:6])
print("place | windows of 100 m | orange patches from 0.08 m2 | of these with a dark neutral infrared-bright patch within 0.4 m | such dark pixels | share of plants")
for l,s in tot.items(): print("  %-26s %3d %5d %5d %6d  %.3f"%(l,s[0],s[1],s[2],s[3],s[4]/s[0]))
