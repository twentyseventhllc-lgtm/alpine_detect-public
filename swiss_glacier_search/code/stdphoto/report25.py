"""report25.py TAG [mode=a] [out=out/tables_TAG.txt]: the final tables: share of the painted remains found at 1, 2, 5, 10, 20, 50 false finds per km2 by the 25 cm network on the 25 cm photos (test25) and, in brackets behind it, by the 10 cm network on the glacier flights (same painted things: same id, number, kind, clothing), each at its own limits"""
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from table25 import *; M="/data/glacier_work/search/net/model/out/"
tag=sys.argv[1]; opt=dict(a.split("=") for a in sys.argv[2:]); mode=opt.get("mode","a"); out=open(O+"/"+opt.get("out",f"out/tables_{tag}.txt"),"w")
def say(*a): s=" ".join(map(str,a)); print(s); out.write(s+"\n")
A,K=cells(tag,mode,"new"); km=float(K.km2.sum()); L=lim(A,K); a0=pd.read_csv(M+"m_final_cells0.csv"); a0=a0[a0.on==1]; k0=pd.read_csv(M+"m_final_cells0.km.csv").km2.sum(); f0=fit(a0.z.values,k0); L0=[round(f0(r),2) for r in RT]
say(f"rates per km2 of ice + 60 m: {RT}"); say(f"limits of the 25 cm network ({len(K)} test cells never flown, newest photo, {km:.2f} km2): {L}; counted there {[round(float((A.z>=l).sum()/km),1) for l in L]}"); say(f"limits of the 10 cm network on glacier flights (477 cells, {k0:.2f} km2): {L0}")
rng=np.random.default_rng(0); C=K.reset_index(drop=True); ix={(e,n):g.z.values for (e,n),g in A.groupby(["E","N"])}; B=[]
for _ in range(300): c=C.iloc[rng.integers(0,len(C),len(C))]; z=np.concatenate([ix.get(k,np.zeros(0)) for k in zip(c.E,c.N)]); f=fit(z,float(c.km2.sum())); B.append([f(r) for r in RT])
say("  uncertainty of the limits (one standard deviation, cells drawn again):",np.round(np.std(B,0),2).tolist())
for y,k in K.groupby("year"): a=A[A.year==y]; say(f"  photos of {y}: {len(k)} cells, {k.km2.sum():.2f} km2, false finds per km2 at these limits: {[round(float((a.z>=l).sum()/k.km2.sum()),1) for l in L]}")
Ao,Ko=cells(tag,mode,"old")
if len(Ko): say(f"  older photos (2017 to 2022, not used by the search): {len(Ko)} cells, {Ko.km2.sum():.2f} km2: {[round(float((Ao.z>=l).sum()/Ko.km2.sum()),1) for l in L]}")
T=painted(tag,mode); r=T[T.what=="remains"]; p=pd.read_csv(M+"m_final_painted.csv"); p=p.merge(T[["id","n","ground","year25"]],on=["id","n"]); p=p[p.what=="remains"]
def line(name,g,h): say(f"  {name:<18}{len(g):5d}   {share(g,L):<22} [{share(h,L0)}]")
say(f"painted remains found in % at these rates, 25 cm network [10 cm network on glacier flights]"); line("ALL",r,p)
for c in ("kind","clothing","light","ground"):
    for k,g in r.groupby(c): line(f"{c} {k}",g,p[p[c]==k])
for (a,b),g in r.groupby(["light","ground"]): line(f"{a}, {b}",g,p[(p.light==a)&(p.ground==b)])
for (a,b),g in r[r.light=="sun"].groupby(["kind","ground"]): line(f"sun, {a}, {b}",g,p[(p.light=="sun")&(p.kind==a)&(p.ground==b)])
for k,g in r.groupby("year25"): say(f"  photo of {k:<9}{len(g):5d}   {share(g,L)}")
h=T[T.what!="remains"]; say(f"  harmless painted things (stones, wood ...) that pass: {len(h)}   {share(h,L)}")
v=r[r.contrast.abs()>=.1]; say(f"  remains with a contrast of at least .1: {len(v)}   {share(v,L)}")
