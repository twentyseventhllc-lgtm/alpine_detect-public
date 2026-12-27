import pandas as pd,sys,time; from chips import *
t0=time.time(); D=pd.read_pickle(S+"/search/out/sweep25_a.pkl"); s=D[D.ice&(D.area>=.1)&(D.nir_r>=1.5)&(D.n15<=4)]; print(len(s)); s=s.sample(80,random_state=3).reset_index(drop=True); s.to_csv(S+"/search/look/ice_try.csv")
print(sheets([(r.flight,r.E,r.N,f"{i} q{r.nir_r:.2f} {r.area:.2f} R{r.R:.1f} N{r.NIR:.1f}") for i,r in enumerate(s.itertuples())],S+"/search/look/ice_%d.jpg",workers=4),round(time.time()-t0),"s")
