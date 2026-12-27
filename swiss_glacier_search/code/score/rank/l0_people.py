from things import *
T=pd.read_pickle(O+"things_v.pkl"); M=pd.read_pickle(O+"people_s1.pkl"); q=T.loc[M.thing.unique()]; a=q[["Eb","Nb","flight","zone"]]; b=pd.read_csv(O+"list1.csv"); pd.concat([a,b]).drop_duplicates(["Eb","Nb","flight"]).to_csv(O+"list1.csv",index=False); a.to_csv(O+"list0.csv",index=False); print(len(a),len(b))
