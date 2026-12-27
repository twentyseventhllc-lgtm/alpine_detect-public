# same test, limits set so that the thing itself passes with a margin; many windows on moraine, rock and ice of the three flights of that day
import sys,os; os.environ["OMP_NUM_THREADS"]="1"; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,fastread; from nirsweep3 import K; from colscan import to_rgb; from icenow import on; from concurrent.futures import ThreadPoolExecutor
F=["kry-2025-09-18t11020000","kry-2025-09-18t11100000","kry-2025-09-18t11180000"]; rng=np.random.default_rng(5)
C=[(2654826.5,1155272.1,F[0],"the thing")]
P=np.c_[rng.uniform(2653200,2659500,400),rng.uniform(1153800,1158600,400)]; ice=on(P[:,0],P[:,1],0); near=on(P[:,0],P[:,1],30)
C+=[(x,y,None,"ice") for x,y in P[ice][:14]]+[(x,y,None,"rock and moraine within 300 m of ice") for x,y in P[~ice&near][:26]]
def rd(c):
    e,n,k0,l=c
    for k in ([k0] if k0 else F):
        try: d=fastread.read(K[k]["nrgb"],e-40,n-40,e+40,n+40,conns=2)
        except Exception as x: continue
        if d["valid"].mean()>.6: return c,d
    return c,None
with ThreadPoolExecutor(4) as x: Q=list(x.map(rd,C))
tot={}; f=lambda z:cv2.GaussianBlur(z,(0,0),.6)
for (e,n,_,l),d in Q:
    if d is None: continue
    a=d["img"].astype(np.float32); t=to_rgb(d["img"],"NRGB").astype(np.float32); N=f(a[...,0])/17458.; R,G,B=[f(t[...,i])/v for i,v in enumerate((.4517,.4850,.4336))]
    org=(R/G>1.25)&(G/B>1.1)&(R>.6)&(N/R>1.25)&(N/R<2.); drk=(N/R>2.1)&(N>1.2)&(G/B<1.1)&(R<1.05); bright=N>1.2
    c,lb,st,ce=cv2.connectedComponentsWithStats(org.astype(np.uint8),connectivity=8); nr=cv2.dilate((drk).astype(np.uint8),np.ones((9,9),np.uint8))>0; big=[i for i in range(1,c) if st[i,4]>=5]; both=[i for i in big if (nr&(lb==i)).any()]; s=tot.setdefault(l,[0,0,0,0]); s[0]+=1; s[1]+=len(big); s[2]+=len(both); s[3]+=int((drk&v).sum() if (v:=d["valid"]) is not None else 0)
    if both: print("   together:",l,"%.0f %.0f"%(e,n),[(round(e-40+ce[i][0]*.1,1),round(n+40-ce[i][1]*.1,1),"%.2f m2"%(st[i,4]*.01)) for i in both][:6])
for l,s in tot.items(): print("%-38s windows %3d | orange patches %4d | with dark infrared-bright patch beside %3d | such dark pixels %5d"%(l,*s))
