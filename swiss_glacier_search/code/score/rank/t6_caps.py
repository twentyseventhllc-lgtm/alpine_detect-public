from s2 import *
X,A,M=load(); 
for d in (X,A): d["edge15"]=np.minimum(d.edge,1.5); d["p6"]=np.maximum(d.patch-6,0); d["pb4"]=np.maximum(d.patchbig-4,0); d["pa"]=np.maximum(d.patcharea-1.5,0); d["hot2"]=np.maximum(d.hot-.02,0)
F0=[f for f in FIN if f not in("edge","inval")]+["edge15"]; F1=[f for f in F0 if f not in("hot","patch","patchbig","patcharea","c99")]+["p6","pb4","pa","hot2"]; F2=[f for f in F1 if f not in("share",)]; F3=[f for f in F1 if f not in("snr","csd","closed","Vsd","qsd")]; F4=[f for f in F1 if f not in ("share","snr","csd","closed","Vsd","qsd","Vhi1","Vlo1","Nlo1")]; F5=[f for f in F1 if f not in("q1","qe","q1lo","qelo","qehi","bgq","enr","egr")]
p=M[(M.kind=="person")&(M.thing>=0)&(M.surface!="rock beside ice")].drop_duplicates("thing"); a=(A.light=="sun")&A.kind.isin(["whole","half"]); n=int(sys.argv[1])
for name,F in dict(asbefore=F0,capped=F1,capped_noshare=F2,capped_nonoise=F3,capped_nonoise_noshare=F4,noground=F5).items():
    sa,sx=scores(A,X,F,(~X.known).values,seeds=(0,1)); s=pd.Series(sx,X.index); q=[]
    for r in p.itertuples():
        z=sa[(a&(A.surface==r.surface)).values]; q.append(float((z<s.get(r.thing,np.nan)).mean()))
    print("==",name,len(F),round(time.time()-t0),"s | place of people among painted bodies: mean",round(np.mean(q),2),"quartiles",np.quantile(q,[.25,.5,.75]).round(2)); rep2(A,X,sa,sx,M,n)
