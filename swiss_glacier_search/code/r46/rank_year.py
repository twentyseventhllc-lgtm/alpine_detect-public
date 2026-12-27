"""rank_year.py LIST STEP [...]: ranks everything one search run found, one list per year, file type and finder.
LIST   i26 c26 (2026: infrared finder, colour finder) | i24 c24 (2024 flights with infrared) | p24 (2024 plain pictures) | i25 c25 (2025, for later: needs score/colour/out/ns3_2025_ir.csv and ns3_2025_colour.csv from sweep4.py)
STEP   first                 table -> things -> first score -> work/LIST_first.pkl and the list of windows work/LIST_win.csv
       fetch SECONDS [CONNECTIONS]   photo windows of the list (kept in work/win, can be started again)
       measure SECONDS       measurements in the windows, real and painted (can be started again)
       second                second score -> work/LIST_real.pkl, work/LIST_painted.pkl (columns s2, rank) and a report with the real people. Colour lists of several years are scored together: rank_year.py c26,c24,p24 second
       prune [KEEP]          deletes the photo windows of things ranked below KEEP (4000) in the second score; their measurements are kept
       all SECONDS           everything one after the other
Another year: add one line to RUNS (table name, painted set of the same file type, number of things that get a window). The painted set must be known to painted46.py and scanned once with  painted46.py scan SET SECONDS."""
from rank46 import *
G4=lambda y: (lambda P: (P.year==y)&(P.file=="nrgb"))
RUNS=dict(i26=dict(tag="ns3_2026",kind="ir",pset="r46",pick=G4(2026),nmax=4500,year=2026),c26=dict(tag="ns3_2026",kind="col",pset="r46",pick=G4(2026),nmax=9999,year=2026),
 i24=dict(tag="ns3_2024i",kind="ir",pset="r46",pick=G4(2024),nmax=10000,year=2024),c24=dict(tag="ns3_2024i",kind="col",file="nrgb",pset="r46",pick=G4(2024),nmax=9999,year=2024),
 p24=dict(tag=["ns3_2024","ns3_2024i"],kind="col",file="rgb",pset="r46",pick=lambda P: (P.year==2024)&(P.file=="rgb"),nmax=9999,year=2024),
 i25=dict(tag="ns3_2025",kind="ir",pset="p25",pick=G4(2025),nmax=6000,year=2025),c25=dict(tag="ns3_2025",kind="col",pset="p25",pick=G4(2025),nmax=9999,year=2025))
TEST=os.environ.get("R46_TEST")=="1"                         # test run: painted set of 2025 instead of the right one, names with t_ in front
if TEST: RUNS={"t_"+k:dict(v,pset="p25",pick=G4(2025)) for k,v in RUNS.items()}
def marks(year):
    """real people and gear marked by hand: E, N, flight, kind, surface, party, fair (seen by their shadow)"""
    if year==2025: M=pd.read_csv(S+"/search/score/people/people.csv"); M["fair"]=M.fair_sample.astype(str).str.startswith("yes"); return M
    M=pd.read_csv(R46+"paint/people.csv"); M=M[M.flight.str[4:8]==str(year)].copy(); M["fair"]=M.fair_sample.astype(str).str.startswith("yes")
    return M.reset_index(drop=True)
KNOWN=pd.DataFrame([(2656000.,1159405.,8.,"parachute of a weather balloon",2024),(2622606.8,1090111.4,8.,"roped party",2024),(2608929.8,1138910.6,8.,"person",2024),
 (2625000.,1089850.,150.,"Breithorn pieces",0),(2602650.,1136800.,150.,"ski and cable car equipment",0)],columns=["E","N","rad","kind","year"])          # told to us beforehand (year 0 = every year)
def blocked(year):
    """marks + known things and areas: nothing there is used as an example of a false alarm"""
    M=marks(year)[["E","N"]].assign(rad=8.); return pd.concat([M,KNOWN[KNOWN.year.isin([0,year])][["E","N","rad"]]],ignore_index=True)
def step_first(L,q):
    M=blocked(q["year"]); ps=dict(name=q["pset"],pick=q["pick"])
    if q["kind"]=="ir": T,Z,A,own=ir_first(q["tag"],ps,M,q["nmax"]); T=T[T.r1<=q["nmax"]]; Z=Z[Z.g.isin(T.index)]
    else: T,Z,A,own=col_first(q["tag"],ps,M,q.get("file")); T["r1"]=1; A["r1"]=1
    pd.to_pickle(dict(T=T,Z=Z,A=A,own=own),W+L+"_first.pkl"); T[["flight","file","E","N"]].to_csv(W+L+"_win.csv",index=False); print(L,"list",len(T),"windows missing",sum(not os.path.exists(name(a,b,c,d)) for a,b,c,d in zip(T.flight,T.file,T.E,T.N)))
def todo(L):
    """things of the list that are not measured yet (windows of measured ones may have been deleted by prune; after final46.py write call "rank_year.py final fetch SEC", it brings back those that are needed for the sheets)"""
    if L=="final": T=pd.read_pickle(FINAL); return T[T.pid<0][["flight","file","E","N"]]
    T=pd.read_pickle(W+L+"_first.pkl")["T"]; f=W+L+"_mreal.pkl"; h=set(pd.read_pickle(f).sig) if os.path.exists(f) else set(); return T[[k not in h for k in sig(T)]][["flight","file","E","N","r1"]]
def step_measure(L,q,lim):
    d=pd.read_pickle(W+L+"_first.pkl"); h=q["kind"]=="col"; X=measure_all(d["T"],d["Z"],W+L+"_mreal.pkl",lim*.65,hue=h); B=measure_all(d["A"],d["own"],W+L+"_mpaint.pkl",lim*.35,painted=True,hue=h); X.to_pickle(W+L+"_X0.pkl"); B.to_pickle(W+L+"_B0.pkl"); print(L,"measured",int(X.edge15.notna().sum()),"of",len(X),"real;",int(B.edge15.notna().sum()),"of",len(B),"painted")
def values(q): return TF+RAW if q["kind"]=="ir" else CTAB+CRAW+(CNIR if q["file4"] else [])
def complete(L,X,B,c):
    """says so when windows or measurements are missing: the numbers of final46.py are too low then"""
    a,b=int(X[c].isna().sum()),int(B[c].isna().sum())
    if a>3 or b>3: print(f"NOT COMPLETE: {L}: {a} real and {b} painted things are not measured yet; repeat  rank_year.py {L} fetch  and  rank_year.py {L} measure")
def step_second(L,q,seeds=(0,1,2)):
    X=pd.read_pickle(W+L+"_X0.pkl"); B=pd.read_pickle(W+L+"_B0.pkl"); complete(L,X,B,"edge15"); X=X[X.edge15.notna()].copy(); B=B[B.edge15.notna()].copy(); q=dict(q,file4=X.file.iloc[0]=="nrgb"); sb,sx=second(B,X,values(q),seeds=seeds)
    if q["kind"]=="ir": sb=sb+.5*B.s1.values; sx=sx+.5*X.s1.values
    B["s2"]=sb; X["s2"]=sx; X["rank"]=X.s2.rank(ascending=False,method="first").astype(int); r=np.sort(sx)[::-1]; B["rank"]=[int((r>x).sum())+1 for x in sb]; B.loc[B.r1>q["nmax"],"rank"]=10**6; X.to_pickle(W+L+"_real.pkl"); B.to_pickle(W+L+"_painted.pkl"); report(L,q,X,B)
SAME={"c24":["c25"],"c25":["c24"]}                             # painted finds of another year with the same file type (16 bit) that help the colour score
def step_colour(Ls):
    """score of all colour lists together -> work/LIST_real.pkl, LIST_painted.pkl"""
    for l in Ls: complete(l,pd.read_pickle(W+l+"_X0.pkl"),pd.read_pickle(W+l+"_B0.pkl"),"c_p")
    X=pd.concat([pd.read_pickle(W+l+"_X0.pkl").assign(list=l) for l in Ls],ignore_index=True); B=pd.concat([pd.read_pickle(W+l+"_B0.pkl").assign(list=l,own=True) for l in Ls]+[pd.read_pickle(W+o+"_B0.pkl").assign(list=l,own=False) for l in Ls for o in SAME.get(l,[]) if o not in Ls and os.path.exists(W+o+"_B0.pkl")],ignore_index=True); X=X[X.c_p.notna()].reset_index(drop=True); B=B[B.c_p.notna()].reset_index(drop=True); sb,sx=second_colour(X,B); B["s2"]=sb; X["s2"]=sx
    for l in Ls:
        x=X[X.list==l].drop(columns="list").reset_index(drop=True); b=B[(B.list==l)&B.own].drop(columns="list").reset_index(drop=True); x["rank"]=x.s2.rank(ascending=False,method="first").astype(int); r=np.sort(x.s2.values)[::-1]; b["rank"]=[int((r>v).sum())+1 for v in b.s2]; x.to_pickle(W+l+"_real.pkl"); b.to_pickle(W+l+"_painted.pkl"); report(l,RUNS[l],x,b); print("   painted red",b[b.clothing=="red"]["rank"].describe()[["50%","max"]].tolist(),"not red",b[b.clothing!="red"]["rank"].describe()[["count","50%","max"]].tolist())
def report(L,q,X,B):
    n=[k for k in (100,200,300,500,700,900,1200,1600,2000,3000) if k<len(X)]; print(L,len(X),"real things,",len(B),"painted; painted above rank",{k:round(float((B["rank"]<=k).mean()),3) for k in n}); print("  by kind at",n[len(n)//2],B.assign(k=B["rank"]<=n[len(n)//2]).groupby("kind").k.mean().round(2).to_dict()); M=marks(q["year"])
    if len(M):
        d,i=cKDTree(X[["E","N"]].values).query(M[["E","N"]].values); M=M.assign(d=d,rank=X["rank"].values[i],s2=X.s2.values[i],A=X.A.values[i]); m=M[M.d<2.].drop_duplicates("rank"); p=m[m.kind.astype(str).str.contains("person")]; print("  marked people with a thing within 2 m:",len(p),"ranks",sorted(p["rank"].tolist())[:60],"| place among the painted ones (0 below all, 1 above all): mean",round(float(np.mean([(B.s2<s).mean() for s in p.s2])),2) if len(p) else "-","| other marks",m[~m.kind.astype(str).str.contains("person")][["kind","rank"]].values.tolist()[:20])
def step_prune(L,q,keep=4000):
    """windows of hopeless things are deleted (their measurements stay in LIST_mreal.pkl)"""
    X=pd.read_pickle(W+L+"_real.pkl"); X=X.drop(columns=["file"]).assign(file=X.file.fillna("nrgb")); N=[name(a,b,c,d) for a,b,c,d in zip(X.flight,X.file,X.E,X.N)]; r=X["rank"].values; ok=set(n for n,k in zip(N,r) if k<=keep); n=b=0
    for g in glob.glob(W+"[cp]2*_win.csv"): T=pd.read_csv(g); ok|=set(name(a,b_,c,d) for a,b_,c,d in zip(T.flight,T.file,T.E,T.N))      # the colour lists use the same windows
    if os.path.exists(FINAL): T=pd.read_pickle(FINAL); T=T[T.pid<0]; ok|=set(name(a,b_,c,d) for a,b_,c,d in zip(T.flight,T.file,T.E,T.N))
    for f,k in zip(N,r):
        if k>keep and f not in ok and os.path.exists(f): b+=os.path.getsize(f); os.remove(f); n+=1
    print(L,"windows deleted",n,round(b/1e6),"MB")
if __name__=="__main__":
    L,st=sys.argv[1],sys.argv[2]; q=RUNS.get(L.split(",")[0]); a=sys.argv[3:]
    if st in("first","all"): step_first(L,q)
    if st in("fetch","all"): fetch(todo(L),float(a[0]) if a else 500,int(a[1]) if len(a)>1 else 6)
    if st in("measure","all"): step_measure(L,q,float(a[0]) if a else 500)
    if st=="prune": step_prune(L,q,int(a[0]) if a else 4000)
    if st in("second","all"): step_second(L,q) if q["kind"]=="ir" else step_colour(L.split(","))
