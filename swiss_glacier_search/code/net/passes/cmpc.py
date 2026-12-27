"""cmpc.py TAG : compares marks_TAG.txt and marks2_TAG.txt with the private key keyc_TAG.csv; writes open_TAG.csv (real things left open)"""
import pandas as pd,sys
t=sys.argv[1]; P="/data/glacier_work/search/net/passes/"; K=pd.read_csv(P+f"keyc_{t}.csv"); g=lambda f:set(int(x) for x in open(P+f).read().replace("\n",",").split(",") if x.strip()); m1,m2=g(f"marks_{t}.txt"),g(f"marks2_{t}.txt")
C=K[K.control==1].copy(); C["m1"]=C.i.isin(m1); C["m2"]=C.i.isin(m2); print("tests",len(C),"marked 1st",C.m1.sum(),"2nd",C.m2.sum()); print(C[[c for c in "i E N score year area kind clothing light m1 m2".split() if c in C]].to_string(index=False))
R=K[(K.control==0)&K.i.isin(m2)]; print("real",(K.control==0).sum(),"marked 1st",((K.control==0)&K.i.isin(m1)).sum(),"2nd",len(R)); R[["E","N","flight","i","area"]].to_csv(P+f"open_{t}.csv",index=False)
if "v" in sys.argv: print(R[["i","E","N","score","flight","area"]].to_string(index=False))
