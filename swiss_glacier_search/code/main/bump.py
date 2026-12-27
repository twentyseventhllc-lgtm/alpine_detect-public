"""does a thing stand above the ground in the 3D points of a flight? controls: people, boulders"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np
from copc import points
B="https://data.geo.admin.ch/ch.swisstopo.spezialbefliegungen/{0}/{0}-pointcloud.copc.laz"
def bump(fid,E,N,name=""):
    q=points(B.format(fid),E-6,N-6,E+6,N+6); x,y,z=np.array(q.x),np.array(q.y),np.array(q.z); d=np.hypot(x-E,y-N); far=(d>1.2)&(d<5); A=np.stack([np.ones_like(x),x-E,y-N,(x-E)**2,(y-N)**2,(x-E)*(y-N)],1)
    if far.sum()<20: print(name,"too few points",len(x)); return
    c,*_=np.linalg.lstsq(A[far],z[far],rcond=None); r=z-A@c; s=1.48*np.median(np.abs(r[far]-np.median(r[far]))); n=d<.6; print(f"{name:34s} {fid[4:20]} points within 0.6 m {n.sum():2d}, highest {r[n].max():5.2f} m, middle {np.median(r[n]):5.2f} m, scatter around {s:.2f} m, density {len(x)/144:.1f}/m2")
if __name__=="__main__":
    bump("kry-2025-09-18t11020000",2654826.45,1155272.1,"RED THING 2025")
    bump("kry-2025-09-18t10460000",2658694.0,1157882.8,"person (red/white)")
    bump("kry-2025-09-18t10460000",2658696.0,1157885.2,"person (dark)")
    bump("kry-2025-09-18t10160000",2657122.0,1157585.0,"boulder 1.2 m")
    bump("kry-2025-09-18t11180000",2655582.5,1154329.5,"boulder on ice")
    bump("kry-2024-08-22t08560000",2656000.1,1159405.1,"RED THING 2024 (Lauteraar arm)")
    bump("kry-2024-08-22t08560000",2656114.5,1158886.7,"brown boulder on ice 2024")
    bump("kry-2023-08-22t09110000",2655459.5,1155822.2,"person in the group 2023")
    bump("kry-2023-08-22t09110000",2656346.4,1156540.9,"person of two 2023")
