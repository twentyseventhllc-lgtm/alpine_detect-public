from draw import *; from fetch import get,name
T=pd.read_pickle(O+"things_v.pkl"); r=lambda s: (-s).rank(); T["rk"]=((r(T.v_b)+r(T.v_e))/2).rank(); T=T.sort_values("rk"); T=T[[os.path.exists(name(f,e,n)) for f,e,n in zip(T.flight,T.Eb,T.Nb)]]; print(len(T),"with a window; in the first 3000:",int((T.rk<=3000).sum()))
os.makedirs(O+"look",exist_ok=True)
for z in "AB":
    q=T[(T.zone==z)&(T.rk<=3000)].sample(40,random_state=4).sort_values("rk"); sheet([tile(get(a.flight,a.Eb,a.Nb),a.E,a.N,f"{int(a.rk)} q{a.nir_max:.1f} a{a.amax:.1f} n{int(a.n40)}") for a in q.itertuples()],O+f"look/top3000_{z}.jpg")
