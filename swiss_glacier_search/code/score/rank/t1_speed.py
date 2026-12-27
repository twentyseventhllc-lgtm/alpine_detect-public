import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,time,json; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd,fastread; K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
D=pd.read_csv(S+"/search/out/nirsweep_2025.csv",nrows=400000); D=D[D.flight=="kry-2025-09-06t10400000"].sample(30,random_state=1); u=K["kry-2025-09-06t10400000"]["nrgb"]; t0=time.time(); t,p,m,res,X,Y,nd=fastread.page(u); print("page",p.shape,p.is_tiled,p.tilelength,p.tilewidth,p.planarconfig,p.compression,p.predictor,"res",res,"mask",m is not None,"nodata",nd,round(time.time()-t0,2),"s; mean bytes per block",int(np.mean([c for c in p.databytecounts if c])))
from concurrent.futures import ThreadPoolExecutor
t0=time.time(); [fastread.read(u,r.E-10,r.N-10,r.E+10,r.N+10,conns=4) for r in D.itertuples()]; print("30 windows of 20 m one after another",round(time.time()-t0,2),"s")
D=pd.read_csv(S+"/search/out/nirsweep_2025.csv",nrows=400000); D=D[D.flight=="kry-2025-09-06t10400000"].sample(60,random_state=2); t0=time.time(); c0=time.process_time()
with ThreadPoolExecutor(4) as q: list(q.map(lambda r: fastread.read(u,r[0]-10,r[1]-10,r[0]+10,r[1]+10,conns=4),D[["E","N"]].values.tolist()))
print("60 windows of 20 m, 4 side by side",round(time.time()-t0,2),"s; cpu",round(time.process_time()-c0,2))
D=pd.read_csv(S+"/search/out/nirsweep_2025.csv",nrows=400000); D=D[D.flight=="kry-2025-09-06t10400000"].sample(30,random_state=3); t0=time.time(); c0=time.process_time()
with ThreadPoolExecutor(4) as q: list(q.map(lambda r: fastread.read(u,r[0]-17,r[1]-17,r[0]+17,r[1]+17,conns=4),D[["E","N"]].values.tolist()))
print("30 windows of 34 m, 4 side by side",round(time.time()-t0,2),"s; cpu",round(time.process_time()-c0,2))
