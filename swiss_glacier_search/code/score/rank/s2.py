"""s2.py [variants]: second score (table + photo) of the things of list2; report; writes ranked.pkl (real), pranked.pkl (painted)"""
from m3_raw import *
def load():
    X=load_real("things_f.pkl"); X=X[X.r1<=NMAX]; A=pd.read_pickle(O+"ptable_f.pkl").merge(pd.read_pickle(O+"pmeas.pkl"),on=["id","v"],suffixes=("","_m")); M=pd.read_pickle(O+"people_f.pkl"); return X,A,M
NMAX=int(os.environ.get("NMAX","9000"))
# values that differ between people and painted things for reasons of the place, or that could betray the painting: left out of the final score
OUTS=["eV","tV","grain","grainN","aniso"]
FIN=[f for f in TAB+RAW if f not in OUTS]
def rep2(A,X,sa,sx,M,n=3000):
    c=np.sort(sx)[::-1][min(n,len(sx)-1)]; ok=(sa>c)&(A.r1.values<=NMAX); s=pd.Series(sx,X.index); p=M[(M.kind=="person")&(M.thing>=0)].copy(); p["ok"]=s.reindex(p.thing.values).fillna(-99).values>c; ic=p[p.surface!="rock beside ice"]; ro=p[p.surface=="rock beside ice"]; u=ic.drop_duplicates("thing"); fa=p[p.fair_sample.str.startswith("yes")]; fb=p[p.fair_sample.str.startswith("yes")|p.fair_sample.str.startswith("party")]
    srt=np.sort(sx)[::-1]; rk=lambda i: int((srt>s[i]).sum())+1 if i in s.index else -1
    print(f"  cut {n}: A {int((sx[X.zone.values=='A']>c).sum())} B {int((sx[X.zone.values=='B']>c).sum())} | painted {ok.mean()*100:.1f}% | "+", ".join(f"{k} {ok[A.kind.values==k].mean()*100:.0f}" for k in ("whole","half","bundle","torn"))+" | "+", ".join(f"{k} {ok[A.surface.values==k].mean()*100:.0f}" for k in ("clean ice","dirty ice","debris","rock","snow"))+f" | shade {ok[A.light.values=='shade'].mean()*100:.0f}"); print(f"     people on ice {ic.ok.mean()*100:.0f}% of {len(ic)} (things {u.ok.mean()*100:.0f}% of {len(u)}), fair {fa.ok.mean()*100:.0f}% of {len(fa)}, fair with party {fb.ok.mean()*100:.0f}% of {len(fb)}, rock {ro.ok.mean()*100:.0f}% of {len(ro)} | Breithorn ranks {[rk(i) for i in M[M.party=='Breithorn band'].thing]} | gear {[rk(i) for i in M[(M.kind!='person')&(M.party!='Breithorn band')&(M.thing>=0)].thing.unique()]}",flush=True); return ok,c
if __name__=="__main__":
    X,A,M=load(); fr=(~X.known).values; print(len(X),"real things measured of",int((pd.read_pickle(O+"things_f.pkl").r1<=NMAX).sum()),"| painted",len(A),round(time.time()-t0,1),"s"); n=int(sys.argv[1]) if len(sys.argv)>1 else 3000
    for name,F in {"table only":TAB,"all":TAB+RAW,"final set":FIN,"without neighbour counts":[f for f in FIN if f not in("c15","c40","cal","hot","patch","patchbig","patcharea","c99")]}.items():
        sa,sx=scores(A,X,F,fr,seeds=(0,)); print("==",name,len(F),"values",round(time.time()-t0),"s"); rep2(A,X,sa,sx,M,n)
