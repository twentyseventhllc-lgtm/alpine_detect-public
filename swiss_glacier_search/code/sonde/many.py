import sys,time; sys.dont_write_bytecode=True; sys.path.insert(0,".")
from sh import summaries
t=time.time()
for a in sys.argv[1:]:
    s,x,y=a.split(":"); R=summaries(s,x,y); print(s,x,y,len(R),"summaries",round(time.time()-t),"s",flush=True)
