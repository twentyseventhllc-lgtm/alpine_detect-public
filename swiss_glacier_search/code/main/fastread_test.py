import sys,time,json; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, kry, fastread
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
f=K["kry-2025-09-06t10480000"]; u=f["nrgb"]
import rasterio
r=kry.opened(u); print(r.profile["blockxsize"],r.profile["blockysize"],r.profile.get("compress"),r.profile.get("interleave"),r.nodata,r.mask_flag_enums,r.shape)
for E,N,s in ((2624900,1089800,60),):
    t=time.time(); b=fastread.read(u,E,N,E+s,N+s); t2=time.time(); a=kry.read(u,E,N,E+s,N+s); t3=time.time()
    print("fast",round(t2-t,1),"s, old",round(t3-t2,1),"s",a["img"].shape,b["img"].shape,"identical",np.array_equal(a["img"],b["img"]),"mask identical",np.array_equal(a["valid"],b["valid"]),"same corner",abs(a["E0"]-b["E0"])<1e-6,abs(a["N1"]-b["N1"])<1e-6)
E,N=2625100,1089800; fastread.read(u,E,N,E+20,N+20); t=time.time(); b=fastread.read(u,E,N,E+200,N+200); print("fast 200 m",round(time.time()-t,1),"s",b["img"].shape,b["valid"].mean())
