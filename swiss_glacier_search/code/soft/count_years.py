import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
from nirsweep3 import jobs,K
for y in range(2012,2024):
    C=jobs(str(y),"colour","rgb"); F={k["id"] for k in K.values() if k["id"].startswith(f"kry-{y}") and k["rgb"]}; print(y,"flights",len(F),"cells of 200 m on ice",len(C),"with more than one flight",sum(len(v)>1 for v in C.values()),flush=True)
