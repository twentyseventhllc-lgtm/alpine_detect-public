import sys,time,resource,cProfile,pstats,io; from sweep4 import *; import fastread; from nirsweep3 import K,colscan,judge,jobs; import pandas as pd
cpu=lambda: resource.getrusage(resource.RUSAGE_SELF).ru_utime+resource.getrusage(resource.RUSAGE_SELF).ru_stime
P=pd.read_csv(S+"/search/score/colour/out/plain24.csv"); C=jobs("2024","colour","rgb"); R=[]; pr=cProfile.Profile(); N=0
for e,n in P.sample(400,random_state=3).values:
    fid,kind=C[(e,n)][0]; t,c=time.time(),cpu(); d=fastread.read(K[fid]["rgb"],e-6,n-6,e+206,n+206,conns=4); a=(time.time()-t,cpu()-c)
    if d["valid"].mean()<.6: continue
    t,c=time.time(),cpu(); pr.enable(); T=colscan(d,"RGB",e,n,e+200,n+200,fid); T=T.assign(file="rgb") if len(T) else T; judge(T,e,n,e+200,n+200); pr.disable(); R.append((*a,time.time()-t,cpu()-c)); N+=1
    if N>=8: break
print("mean seconds: read",np.mean(R,0).round(2)[0],"cpu",np.mean(R,0).round(2)[1],"| colour scan",np.mean(R,0).round(2)[2],"cpu",np.mean(R,0).round(2)[3],d["img"].shape); s=io.StringIO(); pstats.Stats(pr,stream=s).sort_stats("tottime").print_stats(14); print("\n".join(l[:150] for l in s.getvalue().splitlines()[6:24]))
