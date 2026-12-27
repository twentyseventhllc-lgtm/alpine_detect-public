"""report.py: honest shares: found by the search x above the cut, painted things and real people -> shares.csv"""
from things import *
import math
A=pd.read_pickle(O+"pranked.pkl"); X=pd.read_pickle(O+"ranked.pkl"); M=pd.read_pickle(O+"people_f.pkl"); m=pd.read_csv(S+"/search/score/paint/painted.csv",low_memory=False); m=m[~m.surface.isin(["water","unclear"])]; NC=int(os.environ.get("NCUT","3000")); m=m.merge(A[["id","v","ok","s2","rank"]],on=["id","v"],how="left"); m["ok"]=m.ok.fillna(False).astype(bool); m["ord"]=m.clothing.isin(["dark","blue","red","olive","wool"])
def ci(k,n):
    if n==0: return "-"
    p=k/n; z=1.96; d=1+z*z/n; c=(p+z*z/2/n)/d; h=z*math.sqrt(p*(1-p)/n+z*z/4/n/n)/d; return f"{100*p:.0f} ({100*(c-h):.0f}-{100*(c+h):.0f})"
R=[]
def line(name,q): f,o,n=int(q.found.sum()),int(q.ok.sum()),len(q); R.append(dict(group=name,n=n,found=ci(f,n),kept_of_found=ci(o,f),both=ci(o,n)))
line("painted: all",m); line("painted main set only",m[m.v==0]); line("sun",m[m.light=="sun"]); line("shade",m[m.light=="shade"]); s=m[m.light=="sun"]
for c in ("kind","clothing","surface","fading"):
    for k,g in s.groupby(c): line(f"sun, {c}: {k}",g)
line("sun, ordinary clothing",s[s.ord]); 
for k,g in s[s.ord].groupby("kind"): line(f"sun, ordinary clothing, {k}",g)
for k,g in s[s.ord&s.kind.isin(["whole","half"])].groupby("surface"): line(f"sun, ordinary clothing, body, {k}",g)
T=pd.DataFrame(R); print(T.to_string(index=False)); T.to_csv(O+"shares.csv",index=False)
p=M[M.kind=="person"].copy(); top=set(X.index[X["rank"]<=NC]); p["found"]=p.found.astype(bool); p["intab"]=p.thing>=0; p["ok"]=p.thing.isin(top); p["rk"]=X["rank"].reindex(p.thing).values
def ln(name,q): f=int(q.intab.sum()); o=int(q.ok.sum()); print(f"{name:45s} people {len(q):4d} | in the spot table {ci(f,len(q)):15s} | of these above the cut {ci(o,f):15s} | both {ci(o,len(q))}")
ice=p.surface!="rock beside ice"; fa=p.fair_sample.str.startswith("yes"); fb=fa|p.fair_sample.str.startswith("party"); print("\nREAL PEOPLE (living)"); ln("all marked",p); ln("on ice, snow, debris",p[ice]); ln("best estimate (seen by their shadow)",p[fa]); ln("the same with their parties",p[fb]); ln("rock beside the ice",p[~ice])
for k in ("snow","clean ice","dirty ice","debris"): ln("  "+k,p[p.surface==k])
u=p[ice&p.intab].drop_duplicates("thing"); print("things that hold people on ice, snow, debris:",len(u),"above the cut",int(u.ok.sum())); g=p[ice].groupby("party").ok.any(); print("parties on ice, snow, debris:",len(g),"with at least one tile above the cut",int(g.sum()),"| missing:",list(g.index[~g])); g=p[fb].groupby("party").ok.any(); print("best-estimate parties",len(g),"with a tile",int(g.sum()))
print("Breithorn pieces: ranks",X["rank"].reindex(M[M.party=="Breithorn band"].thing).tolist()); q=M[(M.kind!="person")&(M.thing>=0)]; print("gear and unsure:",[(a,b) for a,b in zip(q.party,X["rank"].reindex(q.thing).tolist())])
# are real people ranked like painted ones? share of painted bodies (sun, same kind of ground) that stand below them
a=A[(A.light=="sun")&A.kind.isin(["whole","half"])]; Q=[]
for r in u.itertuples():
    z=a[a.surface==r.surface]; s2=X.s2.get(r.thing,np.nan); Q.append((r.surface,float((z.s2<s2).mean()) if len(z) and s2==s2 else 0.))
Q=pd.DataFrame(Q,columns=["surface","q"]); print("place of real people among painted bodies on the same ground (0 = below all, .5 = like them, 1 = above all): mean",round(Q.q.mean(),2),"quartiles",Q.q.quantile([.25,.5,.75]).round(2).tolist(),"by ground",Q.groupby("surface").q.mean().round(2).to_dict())
for n in (1000,1500,2000,2500,3000,3500,4000,5000):
    c=np.sort(X.s2.values)[::-1][min(n,len(X)-1)]; print(f"cut {n}: zone A {int(((X.s2>c)&(X.zone=='A')).sum())}, painted kept {np.mean((A.s2>c)&(A.r1<=int(os.environ.get('NMAX','9000'))))*100:.1f}%, people on ice kept {np.mean(p[ice&p.intab].thing.isin(set(X.index[X.s2>c])))*100:.0f}%")
