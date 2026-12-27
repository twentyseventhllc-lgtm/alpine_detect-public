import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import time, numpy as np, cv2, json
from kry import read
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
C=[("red thing 2025","kry-2025-09-18t11020000",2654826.45,1155272.1),("person red/white","kry-2025-09-18t10460000",2658694.0,1157882.7),("person dark","kry-2025-09-18t10460000",2658696.05,1157885.2),("rusty boulder","kry-2025-09-18t10160000",2657122.0,1157585.0),("Breithorn F 2025","kry-2025-09-06t10400000",2624977.0,1089825.4),("Breithorn E 2025","kry-2025-09-06t10400000",2625053.0,1089902.3),("Breithorn 3 2025","kry-2025-09-06t10400000",2625033.5,1089879.6)]
for nm,fid,E,N in C:
    for lv in (None,0,1):
        t=time.time(); d=read(K[fid]["nrgb"],E-15,N-15,E+15,N+15,level=lv); x=d["img"].astype(np.float32); r=d["res"]; dt=time.time()-t
        if r<.15: x=cv2.GaussianBlur(x,(0,0),.8)
        q=x[...,0]/np.maximum((x[...,1]+x[...,2])/2,1); q/=np.median(q[d["valid"]]) if d["valid"].any() else 1; Y,X=np.mgrid[:q.shape[0],:q.shape[1]]; dist=np.hypot(d["E0"]+(X+.5)*r-E,d["N1"]-(Y+.5)*r-N); m=dist<.7; far=(dist>3)&d["valid"]
        print(f"{nm:18s} level {lv} pixel {r:.2f} m: strongest {q[m].max():.2f}, area over 1.4: {(q[m]>1.4).sum()*r*r:.2f} m2; ground: spread {np.std(q[far]):.3f}, 99.99% {np.percentile(q[far],99.99):.2f}; {dt:.1f} s")
