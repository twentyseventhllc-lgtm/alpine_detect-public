import pandas as pd,numpy as np
O="/data/glacier_work/search/score/colour/out/"
C="E N area length width nir_r top share NIR R G B bgq ground nirabs pas z low5 flight".split()
d=pd.read_csv(O+"ns3_2025_ir.csv",usecols=C,dtype={c:"float32" for c in C if c not in("E","N","flight","low5")}); d["flight"]=d.flight.astype("category"); d.to_pickle("ir25.pkl"); print(len(d),d.pas.value_counts().to_dict(),d.memory_usage(deep=True).sum()/1e6)
q=d[(abs(d.E-2642838.7)<40)&(abs(d.N-1109485)<40)].copy(); q["dist"]=np.hypot(q.E-2642838.7,q.N-1109485); print(q.sort_values("dist").drop(columns=["bgq","nirabs","low5"]).to_string())
