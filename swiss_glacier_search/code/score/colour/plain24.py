"""cells of 2024 on ice that no infrared flight of 2024 covers -> out/plain24.csv (e,n); these need the colour search on the plain pictures only"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import pandas as pd; from nirsweep3 import jobs,K
C=jobs("2024","both","nrgb"); P=[c for c,f in C.items() if all(k=="rgb" for _,k in f)]; I=[c for c in C if c not in set(P)]
print("2024 cells",len(C),"with an infrared flight",len(I),"plain only",len(P)); pd.DataFrame(P,columns=["e","n"]).to_csv(S+"/search/score/colour/out/plain24.csv",index=False)
for y in ("2025","2026"): D=jobs(y,"both","nrgb"); print(y,"cells",len(D),"plain only",sum(all(k=="rgb" for _,k in f) for f in D.values()))
