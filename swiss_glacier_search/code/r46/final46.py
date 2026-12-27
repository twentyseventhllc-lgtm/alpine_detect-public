"""final46.py [write] [YEAR:NUMBER ...] (default 2026:1100 2024:2200): cuts of all lists, joining of infrared and colour things, doubles, painted controls, random order.
The cut is set year by year so that every list loses the same share of its painted remains and the number of things comes out as wanted (TARGET).
write -> work/final.pkl (one line per tile), key_private.csv, work/sensitivity.csv; without write only the numbers.
Another review (for example 2025): set R46_OUT=/new/folder/ and give 2025:1500; sheets, zoom files and key then go there"""
from rank_year import *
import math
P_="t_" if TEST else ""; ALL={2026:("i26","c26"),2024:("i24","c24","p24"),2025:("i25","c25")}; _a=[a.split(":") for a in sys.argv[1:] if ":" in a] if os.path.basename(sys.argv[0])=="final46.py" else []; TARGET={int(a):int(b) for a,b in _a} or {2026:1100,2024:2200}; YEARS={y:ALL[y] for y in TARGET}; NCTRL=200; COLS=27
NAMES={"i":"infrared","c":"colour","p":"colour"}
def load():
    R={}
    for y,Ls in YEARS.items():
        for L in Ls:
            f=W+P_+L
            if os.path.exists(f+"_real.pkl"): X=pd.read_pickle(f+"_real.pkl"); B=pd.read_pickle(f+"_painted.pkl"); X["list"]=L; B["list"]=L; X["year"]=y; B["year"]=y; B["sc"]=np.where(B["rank"]>=10**6,-99.,B.s2); R[L]=(X,B)
    return R
def basic(T,L):
    """the columns of a tile, the same for real and painted, infrared and colour"""
    ir=L[0]=="i"; o=T[["E","N","flight","file","s2","list","year","A"]].copy(); o["area"]=T.ag if ir else T["at"]; o["length"]=T.lmax if ir else T.length; o["width"]=T.width
    for c in "RGB": o[c]=T[c]
    o["NIR"]=T.NIR if "NIR" in T else np.nan; o["nir_r"]=T.nir_max if ir else o.NIR/((o.R+o.G)/2).clip(lower=.05); o["top"]=T.top if ir else np.nan; o["found_by"]=NAMES[L[0]]; o["known"]=T.known if "known" in T else False; o["pid"]=T.pid if "pid" in T else -1; o["pv"]=T.pv if "pv" in T else -1; o["src"]=T.index; return o
def merge(K,cut):
    """kept things of one year -> one line per thing: colour and infrared within 1.5 m joined, doubles of overlapping strips (3 m) dropped"""
    A=pd.concat([K[L] for L in K],ignore_index=True); A["margin"]=[s-cut[l] for s,l in zip(A.s2,A.list)]; A["pr"]=A.list.str[0].map(dict(i=0,c=1,p=2)); A=A.sort_values(["pr","margin"],ascending=[True,False]).reset_index(drop=True); X=A[["E","N"]].values; T=cKDTree(X); live=np.ones(len(A),bool); fb=A.found_by.tolist(); cs=np.full(len(A),np.nan); doubles=0
    for i in range(len(A)):
        if not live[i]: continue
        for j in T.query_ball_point(X[i],3.):
            if j<=i or not live[j]: continue
            d=np.hypot(*(X[i]-X[j])); same=A.flight[i]==A.flight[j] and A.file[i]==A.file[j]
            if A.list[i][0]=="i" and A.list[j][0]=="c" and d<=1.5: live[j]=False; fb[i]="infrared+colour"; cs[i]=A.s2[j]
            elif not same: live[j]=False; doubles+=1
    A["found_by"]=fb; A["colour_score"]=cs; return A[live].reset_index(drop=True),doubles
def at_loss(R,y,loss):
    cut={}; K={}
    for L in YEARS[y]:
        if L not in R: continue
        X,B=R[L]; cut[L]=float(np.quantile(B.sc,loss)); k=X[X.s2>cut[L]]; K[L]=basic(k,L)
    A,d=merge(K,cut); return A,cut,d
def choose(R,y,n):
    lo,hi=0.,1.
    for _ in range(22):
        m=(lo+hi)/2; A,c,d=at_loss(R,y,m)
        if len(A)>n: lo=m
        else: hi=m
    return at_loss(R,y,hi)+(hi,)
def ci(k,n):
    if n==0: return "-"
    p=k/n; z=1.96; q=1+z*z/n; c=(p+z*z/2/n)/q; h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/q; return f"{100*p:.0f} % ({100*(c-h):.0f}-{100*(c+h):.0f})"
def painted_state(R,cut,y):
    """every painted thing of the year: found by the finders at all (hits), above which cut"""
    pset=RUNS[P_+YEARS[y][0]]["pset"]
    M=pd.concat([PT.meta(pset)[q["pick"](PT.meta(pset))] for L,q in RUNS.items() if L.replace("t_","") in R and q["year"]==y]).drop_duplicates(["pid","pv"]).set_index(["pid","pv"])
    for L in YEARS[y]:
        if L not in R: continue
        B=R[L][1].set_index(["pid","pv"]); M["f_"+L]=M.index.isin(B.index); M["k_"+L]=M.index.isin(B.index[B.sc>cut[L]])
    I,Cc=PT.hits(pset); h=lambda T: set(zip(T.pid[T.hit],T.pv[T.hit])); a=h(I); b=h(Cc); M["ir_found"]=[i in a for i in M.index]; M["col_found"]=[i in b for i in M.index]; k=[c for c in M if c.startswith("k_")]; M["kept"]=M[k].any(axis=1); M["found"]=M.ir_found|M.col_found; return M
def sens(M,label,rows):
    def line(g,q): rows.append(dict(set=label,group=g,n=len(q),found=ci(int(q.found.sum()),len(q)),kept_of_found=ci(int(q.kept.sum()),int(q.found.sum())),overall=ci(int(q.kept.sum()),len(q)),overall_num=round(float(q.kept.mean()),4) if len(q) else np.nan))
    line("all",M)
    for l,g in M.groupby("light"):
        line(l,g)
        for k in ("whole","half","bundle","torn"): line(f"{l}, {k}",g[g.kind==k])
    for c,g in M[M.light=="sun"].groupby("clothing"): line(f"sun, clothing {c}",g)
    for c,g in M[M.light=="sun"].groupby("surface"): line(f"sun, ground {c}",g)
def main(write):
    R=load(); out=[]; cuts={}; rows=[]; ST=[]
    for y in YEARS:
        if not any(L in R for L in YEARS[y]): continue
        A,cut,dbl,loss=choose(R,y,TARGET[y]); cuts.update(cut); print(y,"things",len(A),"| painted lost at the cut",f"{loss*100:.1f} %","| cuts",{k:round(v,2) for k,v in cut.items()},"| found by",A.found_by.value_counts().to_dict(),"| lists",A.list.value_counts().to_dict(),"| zone A",int(A.A.sum()),"B",int((~A.A.astype(bool)).sum()),"| doubles dropped",dbl); out.append(A)
        M=painted_state(R,cut,y); M["y"]=y; ST.append(M)
        for fi,g in M.groupby("file"): sens(g,f"{y} "+("with infrared" if fi=="nrgb" else "plain picture"),rows)
    F=pd.concat(out,ignore_index=True); Q=pd.DataFrame(rows); print(Q.drop(columns="overall_num").to_string(index=False)); Q.to_csv(os.path.dirname(FINAL)+"/"+P_+"sensitivity.csv",index=False); S_=pd.concat(ST); people(R,cuts,F); 
    if write: controls(R,cuts,F,S_)
def people(R,cut,F):
    """marked people and gear: a spot of the finder within 1 m = found; that spot belongs to a thing above the cut = kept"""
    for y in YEARS:
        M=marks(y)
        if not len(M) or not any(L in R for L in YEARS[y]): continue
        M=M.reset_index(drop=True); P=M[["E","N"]].values; fnd=np.zeros(len(M),bool); kept=fnd.copy(); near=lambda Q,r: cKDTree(Q[["E","N"]].values).query(P)[0]<r if len(Q) else np.zeros(len(M),bool); rk=[[] for _ in range(len(M))]
        for L in YEARS[y]:
            if L not in R: continue
            q=RUNS[P_+L]; X=R[L][0]; f=near(read_ir(q["tag"]) if L[0]=="i" else pd.concat([read_col(t) for t in ([q["tag"]] if isinstance(q["tag"],str) else q["tag"])]),1.); fnd|=f; k=X[X.s2>cut[L]]
            if L[0]=="i": Z=pd.read_pickle(W+P_+L+"_first.pkl")["Z"]; g=near(Z[Z.g.isin(k.index)],1.)
            else: g=near(k,1.5)
            kept|=f&g; d,i=cKDTree(X[["E","N"]].values).query(P)
            for j in range(len(M)):
                if d[j]<3.: rk[j].append(f"{L}:{X['rank'].values[i[j]]}")
        M["found"]=fnd; M["kept"]=kept; M["ranks"]=[" ".join(x) for x in rk]; M["plain"]=M.flight.str.endswith(":rgb"); print(y,"marked by hand:"); print(M.groupby(["plain","kind","fair"])[["found","kept"]].agg(["size","sum"]).to_string()); M.to_csv(os.path.dirname(FINAL)+"/"+P_+f"marks_{y}.csv",index=False)
def controls(R,cut,F,M):
    rng=np.random.RandomState(4627); K=cKDTree(F[["E","N"]].values); C=[]
    for L,(X,B) in R.items(): k=B[B.sc>cut[L]]; b=basic(k,L); b[["kind","clothing","light","surface","true_area"]]=k[["kind","clothing","light","surface","true_area"]]; C.append(b)
    C=pd.concat(C,ignore_index=True); C["pr"]=C.list.str[0].map(dict(i=0,c=1,p=2)); C=C.sort_values("pr"); both=C.groupby(["pid","pv"]).found_by.agg(lambda s: "infrared+colour" if len(set(s))>1 else s.iloc[0]); C=C.drop_duplicates(["pid","pv"]); C["found_by"]=[both[(a,b)] for a,b in zip(C.pid,C.pv)]; C=C[K.query(C[["E","N"]].values)[0]>30]
    mk=pd.concat([marks(y) for y in YEARS],ignore_index=True)
    if len(mk): C=C[cKDTree(mk[["E","N"]].values).query(C[["E","N"]].values)[0]>30]
    C=C.iloc[rng.permutation(len(C))]; C["grp"]=C.year.astype(str)+C.file; g=F.assign(grp=F.year.astype(str)+F.file).grp.value_counts(normalize=True); pick=[]; used=set(); print("painted things that may serve as controls",C.groupby(["grp","kind"]).size().unstack().fillna(0).astype(int).to_string())
    def take(z,want):
        """up to want things of table z, every painted window at most once in all, the clothings as even as possible"""
        cnt={}; m=0
        while m<want:
            q=z[~z.pid.isin(used)]
            if not len(q): break
            q=q.assign(c=[cnt.get(a,0) for a in q.clothing]).sort_values("c",kind="stable"); r=q.iloc[0]; used.add(r.pid); cnt[r.clothing]=cnt.get(r.clothing,0)+1; pick.append(r.name); m+=1
        return want-m
    C=C.reset_index(drop=True); K4=("torn","half","bundle","whole"); short=0
    for grp,sh in sorted(g.items(),key=lambda a: a[1]):                    # smallest group first; what a group cannot give (plain pictures: hardly any torn or half covered ones are found) goes to the next ones
        want=int(round((NCTRL*sh+short)/4)); short=sum(take(C[(C.grp==grp)&(C.kind==k)],want) for k in K4)
    C=C.loc[pick]; print("controls",len(C),C.groupby(["grp","kind"]).size().unstack().to_string())
    G=F.copy(); mk=mk.reset_index(drop=True); ka=np.full(len(G),"",object); P=G[["E","N"]].values
    for r in KNOWN.itertuples(): k=(np.hypot(P[:,0]-r.E,P[:,1]-r.N)<r.rad)&((r.year==0)|(G.year.values==r.year)); ka[k]=r.kind
    if len(mk): d,i=cKDTree(mk[["E","N"]].values).query(P); k=d<3.; ka[k]=("marked "+mk.kind.astype(str)).values[i[k]]
    G["known_as"]=ka
    G["control"]="no"; C["control"]="yes"; G["pid"]=-1; G["pv"]=-1; T=pd.concat([G,C],ignore_index=True); T=T.iloc[np.random.RandomState(1127).permutation(len(T))].reset_index(drop=True); T["sheet"]=T.index//COLS; T["idx"]=T.index%COLS; T["zone"]=np.where(T.A.astype(bool),"A","B"); T["pid"]=T.pid.astype(int); T["pv"]=T.pv.astype(int); T.to_pickle(FINAL)
    o=T.rename(columns=dict(idx="index",s2="score"))[["sheet","index","E","N","flight","score","control","zone","found_by","area","kind","clothing","light","surface","true_area","year","file","list","colour_score","known_as","pid","pv"]].copy(); o[["E","N","area","true_area"]]=o[["E","N","area","true_area"]].round(2); o["score"]=o.score.round(3); o["colour_score"]=o.colour_score.round(3); o.to_csv(OUTD+"key_private.csv",index=False); print("tiles",len(T),"sheets",T.sheet.max()+1,"controls",int((T.control=="yes").sum()),"known",int((T.known_as.fillna("")!="").sum()))
if __name__=="__main__": os.makedirs(OUTD,exist_ok=True); main("write" in sys.argv[1:])
