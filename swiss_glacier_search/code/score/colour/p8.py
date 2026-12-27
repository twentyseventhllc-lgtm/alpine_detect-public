S="/data/glacier_work/search/score/colour/"
p=S+"nirsweep3.py"; s=open(p).read()
s=s.replace('T=colscan(D[w],b,e,n,e+200,n+200,fid); good,weak','T=colscan(D[w],b,e,n,e+200,n+200,fid); T=T.assign(file=kind) if len(T) else T; good,weak')
open(p+".new","w").write(s); import os; os.replace(p+".new",p)
