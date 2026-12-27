"""cmpstd.py TAG [v]: compares marks_TAG.txt (first look) and marks2_TAG.txt (closer look) with the private key; writes open_TAG.csv (real things of the closer look) and first_TAG.csv (all real first marks)"""
import sys,os,pandas as pd
P="/data/glacier_work/search/stdphoto/rev/"; T=sys.argv[1]; K=pd.read_csv(P+f"key_{T}.csv"); rd=lambda f:{int(v) for v in open(f).read().replace("\n",",").split(",") if v.strip()} if os.path.exists(f) else set()
a,b=rd(P+f"marks_{T}.txt"),rd(P+f"marks2_{T}.txt"); K["m1"]=K.i.isin(a); K["m2"]=K.i.isin(b); C=K[K.control==1]; R=K[K.control==0]; print("tests",len(C),"first look",C.m1.sum(),"closer look",C.m2.sum()); print("marks that do not exist",sorted((a|b)-set(K.i))); print("closer marks not in the first look",sorted(b-a)[:20])
if "v" in sys.argv: print(C[["i","score","photo","kind","clothing","light","cover","area","extent","m1","m2"]].to_string(index=False)); 
print("real",len(R),"first",R.m1.sum(),"closer",R.m2.sum()); R[R.m2][["E","N","photo","score","extent","area","i"]].to_csv(P+f"open_{T}.csv",index=False); R[R.m1][["E","N","photo","score","extent","area","i"]].to_csv(P+f"first_{T}.csv",index=False)
