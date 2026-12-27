import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,time,pandas as pd,cProfile,pstats; import t07_sample as t7, nirsweep3 as n3, colscan as c
D=pd.read_csv(S+"/search/score/colour/out/smp_a2026_cells.csv"); D=D[(D.part=="colour")&(D.flight!="none")].iloc[3]; e,n=int(D.e),int(D.n); d=t7.cached(n3.K[D.flight]["nrgb"],e-6.,n-6.,e+206.,n+206.)
t=time.time(); x=c.to_rgb(d["img"],"RGBN"); print("to_rgb",round(time.time()-t,2)); t=time.time(); F=c.field(x,d["valid"],d["res"]); print("field",round(time.time()-t,2)); t=time.time(); T=c.colscan(d,"RGBN",e,n,e+200,n+200,D.flight); print("all",round(time.time()-t,2),len(T)); t=time.time(); n3.infra(d,"RGBN",D.flight,e,n); print("infrared",round(time.time()-t,2))
p=cProfile.Profile(); p.enable(); c.colscan(d,"RGBN",e,n,e+200,n+200,D.flight); p.disable(); pstats.Stats(p).sort_stats("tottime").print_stats(12)
