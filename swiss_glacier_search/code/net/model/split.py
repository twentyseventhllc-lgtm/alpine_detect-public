"""split.py: side(E,N) of the lower left corner of a 200 m cell: 'test' (test blocks of S/search/net/data/blocks.csv), 'train', or 'none' (within 300 m of the common final test set, or block unknown)"""
import csv; S="/data/glacier_work"; B={}
for r in csv.DictReader(open(S+"/search/net/data/blocks.csv")): B[(int(float(r["E0"]))//5000,int(float(r["N0"]))//5000)]=int(r["test"])
F={(float(r["E"]),float(r["N"])) for r in csv.DictReader(open(S+"/search/r46/paint/painted.csv")) if r["typ"]=="24p"}
def near(E,N,size=200.,d=313.): return any(E-d<=e<=E+size+d and N-d<=n<=N+size+d for e,n in F)
def side(E,N,size=200.):
    b=B.get((int(E)//5000,int(N)//5000)); return "none" if b is None or near(E,N,size) else "test" if b else "train"
