import sys,pandas as pd,numpy as np
d=pd.read_csv("col/z/lagp.csv"); q=d[(d.lum<1.2)&(d.lum>-.85)&(d.area>=.1)&(((d.rg>.2)&(d.ir>.2))|((d.bg>.25)&(d.ir>.25))|((d.rg<-.25)&(d.ir>.35)&(d.bg>.1))|((d.rg>.3)))].copy()
q["w"]=(q.rg.abs()+q.bg.abs()*.6+q.ir*.8)*np.sqrt(np.minimum(q.area,.8)); q=q.sort_values("w",ascending=False).reset_index(drop=True); print(len(q)); print(q.head(45).round(2).to_string()); q.to_csv("col/z/lagq.csv",index=False)
