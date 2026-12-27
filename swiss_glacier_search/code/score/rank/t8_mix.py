from s2 import *
X=pd.read_pickle(O+"ranked.pkl"); A=pd.read_pickle(O+"pranked.pkl"); M=pd.read_pickle(O+"people_f.pkl"); print(np.corrcoef(X.s1,X.s2)[0,1],X.s1.std(),X.s2.std())
for w in (0,.25,.5,1.,2.):
    sa=(A.s2+w*A.s1).values; sx=(X.s2+w*X.s1).values; print("weight of the first score",w); rep2(A,X,sa,sx,M,3030)
