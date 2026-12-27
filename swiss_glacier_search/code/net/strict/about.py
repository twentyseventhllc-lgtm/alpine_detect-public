"""about.py TAG PARTS: per thing height, nearest map names, on today's ice or beside, sun, living people the reviewers saw on the same flight within 100 and 300 m, other flagged things within 40 m -> TAG_p/about.csv"""
import sys; from lib import *; import place; from concurrent.futures import ThreadPoolExecutor
tag,n=sys.argv[1],int(sys.argv[2]); P=S+"/search/net/passes/"; F=pd.read_csv(P+f"flags_{tag}.csv"); L=F[(F.control==0)&(F.rkind=="living person")]; import importlib; sys.path.insert(0,S+"/search/net/model")
Q=pd.concat([pd.read_csv(f"{HERE}{tag}_{p}/list.csv").assign(part=p) for p in range(1,n+1)],ignore_index=True)
def one(q):
    h=None; nm=[]
    try: h=round(place.height(q.E,q.N))
    except BaseException: pass
    try:
        a=place.attributes("ch.swisstopo.swissnames3d",q.E,q.N,tol_m=600) or []; s=[]
        for x in a:
            v=x.get("name") or x.get("NAME") or x.get("label") or ""
            if v and v not in s: s.append(v)
        nm=s[:8]
    except BaseException: pass
    return h," / ".join(nm)
with ThreadPoolExecutor(5) as p: R=list(p.map(one,[q for q in Q.itertuples()]))
Q["height"]=[r[0] for r in R]; Q["names_within_600m"]=[r[1] for r in R]; az=[sun(q.E,q.N,q.flight) for q in Q.itertuples()]; Q["sun_from"]=[round(a[0]) for a in az]; Q["sun_height"]=[round(a[1]) for a in az]; Q["shadow_of_1m"]=[round(1/math.tan(math.radians(a[1])),2) for a in az]
def cnt(q,r): m=L[L.flight==q.flight]; return int((np.hypot(m.E-q.E,m.N-q.N)<r).sum())
Q["living_100m"]=[cnt(q,100) for q in Q.itertuples()]; Q["living_300m"]=[cnt(q,300) for q in Q.itertuples()]
for p,g in Q.groupby("part"):
    o=[]
    for q in g.itertuples(): m=g[(np.hypot(g.E-q.E,g.N-q.N)<40)&(g.k!=q.k)]; o.append(" ".join(str(k) for k in m.k))
    g=g.assign(others_within_40m=o); g[["k","E","N","flight","height","names_within_600m","sun_from","sun_height","shadow_of_1m","living_100m","living_300m","others_within_40m"]].to_csv(f"{HERE}{tag}_{p}/about.csv",index=False); print(p,len(g),"no height",int(g.height.isna().sum()),"no names",int((g.names_within_600m=="").sum()))
