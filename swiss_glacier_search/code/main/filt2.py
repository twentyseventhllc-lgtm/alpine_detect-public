import numpy as np,pandas as pd; from filt1 import load
D=load(); KN={"party, clothes and packs (alive)":(2622600.2,1090003.6),"Breithorn largest piece":(2624976.95,1089825.3),"Breithorn C1":(2625053.0,1089902.3),"Breithorn C3":(2625033.5,1089879.6),"Finsteraar red":(2654826.5,1155271.9)}
for k,(e,n) in KN.items(): q=D[np.hypot(D.E-e,D.N-n)<4]; print("==",k); print(q[["E","N","area","length","nir_r","top","share","NIR","R","G","B","bgq","nr","gr","n15","plant"]].round(2).to_string())
print("background infrared/visible (bgq) of all spots, by 0.05:"); h,b=np.histogram(D.bgq,bins=np.arange(.2,1.3,.05)); print([(round(float(x),2),int(y)) for x,y in zip(b,h)])
for lo,hi in ((0,.55),(.55,.65),(.65,.70),(.70,.75),(.75,2)):
    s=D[(D.bgq>=lo)&(D.bgq<hi)]; print(lo,hi,"spots",len(s),"| >=0.2 m2 & >=1.7:",int(((s.area>=.2)&(s.nir_r>=1.7)).sum()),"| not plant & alone:",int(((s.area>=.2)&(s.nir_r>=1.7)&~s.plant&(s.n15<=4)).sum()),"| 1.5-1.7 alone:",int(((s.area>=.2)&(s.nir_r>=1.5)&(s.nir_r<1.7)&~s.plant&(s.n15<=4)).sum()))
