import pandas as pd,numpy as np
D=pd.read_csv("/data/glacier_work/search/out/nirsweep_2025.csv",low_memory=False); 
for c in D.columns[:-1]: D[c]=pd.to_numeric(D[c],errors="coerce")
D=D.dropna(subset=["E","N"]); print(len(D),"spots"); done=[l.split() for l in open("/data/glacier_work/search/out/nirsweep_2025.done")]; km=sum(float(d[3]) for d in done); print(len(done),"cells",round(km,1),"km2")
print(D[["area","length","width","nir_r","top","share","NIR","R","G","B","bgq"]].describe(percentiles=[.5,.9,.99]).round(2).to_string())
KN={"Breithorn largest":(2624977.0,1089825.3),"Breithorn band other":(2625020,1089880),"Theodul lone orange":(2622499.1,1089798.6),"Finsteraar red 18 Sep":(2654826.5,1155271.9),"Findel red spots":(2631458.6,1095602.6)}
for k,(e,n) in KN.items():
    q=D[(np.hypot(D.E-e,D.N-n)<(40 if "other" in k else 4))].copy(); q["d"]=np.hypot(q.E-e,q.N-n); print("==",k); print(q.sort_values("nir_r",ascending=False).head(8)[["E","N","area","length","width","nir_r","top","share","NIR","R","G","B","bgq","d"]].round(2).to_string())
for a in (.12,.2,.3,.5,.8):
    print("area >=",a,{r:int(((D.area>=a)&(D.nir_r>=r)).sum()) for r in (1.5,1.6,1.7,1.8,2.0,2.3)})
