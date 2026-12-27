import sys; from sweep4 import *; from nirsweep3 import jobs; import pandas as pd
C=jobs("2024","both","nrgb"); P=[c for c,f in C.items() if any(k=="nrgb" for _,k in f)]; pd.DataFrame(P,columns=["e","n"]).to_csv(S+"/search/score/colour/out/infra24.csv",index=False); print(len(P))
