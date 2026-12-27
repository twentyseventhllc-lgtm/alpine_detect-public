from s2 import *
X,A,M=load(); 
for d in (X,A): d["edge15"]=np.minimum(d.edge,1.5); d["p6"]=np.maximum(d.patch-6,0); d["pb4"]=np.maximum(d.patchbig-4,0); d["pa"]=np.maximum(d.patcharea-1.5,0); d["hot2"]=np.maximum(d.hot-.02,0); d["sh4"]=np.maximum(d.share-.04,0)
F0=[f for f in FIN if f not in("edge","inval","hot","patch","patchbig","patcharea","c99","share")]+["edge15","p6","pb4","pa","hot2","sh4"]
p=M[(M.kind=="person")&(M.thing>=0)&(M.surface!="rock beside ice")].drop_duplicates("thing"); a=(A.light=="sun")&A.kind.isin(["whole","half"]); n=int(sys.argv[1])
def place(sa,sx):
    s=pd.Series(sx,X.index); q=[float((sa[(a&(A.surface==r.surface)).values]<s.get(r.thing,np.nan)).mean()) for r in p.itertuples()]; return f"mean {np.mean(q):.2f} quartiles {np.quantile(q,[.25,.5,.75]).round(2)}"
use=(~X.known).values; sa,sx=scores(A,X,F0,use,seeds=(0,1)); print("== round 1",len(F0),round(time.time()-t0),"s | place of people:",place(sa,sx)); rep2(A,X,sa,sx,M,n)
for drop in (100,250,500):
    r=(-sx).argsort().argsort(); u=use&(r>=drop); sb,sy=scores(A,X,F0,u,seeds=(0,1)); print("== without the best",drop,"in the fit",round(time.time()-t0),"s | place of people:",place(sb,sy)); rep2(A,X,sb,sy,M,n)
