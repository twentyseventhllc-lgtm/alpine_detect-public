import numpy as np,pandas as pd; from filt1 import load; from icenow import on
D=load(); D["ice"]=on(D.E.values,D.N.values); D.to_pickle("/data/glacier_work/search/out/sweep25_a.pkl"); d=[l.split() for l in open("out/nirsweep_2025.done")]; e=np.array([[float(x[0])+100,float(x[1])+100,float(x[3])] for x in d]); ic=on(e[:,0],e[:,1]); print("cells with the middle on today's ice:",ic.sum(),"km2",round(e[ic,2].sum(),1),"| others km2",round(e[~ic,2].sum(),1))
print("spots on ice",int(D.ice.sum()),"of",len(D),"| plant-like on ice",int((D.ice&D.plant).sum()),"off ice",int((~D.ice&D.plant).sum()))
s=D[D.ice]
for a in (.1,.15,.2,.3): print("on ice, area >=",a,{r:int(((s.area>=a)&(s.nir_r>=r)).sum()) for r in (1.45,1.5,1.55,1.6,1.7,1.8,2.0)},"| alone (n15<=4):",{r:int(((s.area>=a)&(s.nir_r>=r)&(s.n15<=4)).sum()) for r in (1.45,1.5,1.55,1.6,1.7,1.8,2.0)})
for k,(E,N) in {"party":(2622600.2,1090003.6),"Breithorn band":(2625010,1089860),"Unteraar parachute place":(2656000,1159405)}.items(): print(k,"on ice:",on([E],[N])[0])
