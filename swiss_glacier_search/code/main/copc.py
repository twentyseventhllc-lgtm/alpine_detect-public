"""copc.py: points of the photogrammetric point cloud of a glacier flight inside a rectangle"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, laspy, requests, io
from laspy.copc import CopcReader, Bounds
class Web(io.RawIOBase):
    """a file on the server, read by pieces"""
    def __init__(s,u): s.u=u; s.p=0; s.s=requests.Session(); s.s.verify="/root/.ccr/ca-bundle.crt"; s.n=int(s.s.head(u,timeout=60).headers["Content-Length"]); s.c={}
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.p
    def seek(s,o,w=0): s.p=o if w==0 else s.p+o if w==1 else s.n+o; return s.p
    def read(s,k=-1):
        if k<0: k=s.n-s.p
        if k==0: return b""
        for i in range(5):
            r=s.s.get(s.u,headers={"Range":f"bytes={s.p}-{s.p+k-1}"},timeout=120)
            if r.status_code==206: break
        r.raise_for_status(); s.p+=len(r.content); return r.content
    def readinto(s,b): d=s.read(len(b)); b[:len(d)]=d; return len(d)
def points(u,E0,N0,E1,N1):
    c=CopcReader(Web(u)); q=c.query(Bounds(mins=np.array([E0,N0]),maxs=np.array([E1,N1]))); return q
if __name__=="__main__":
    E,N,h=map(float,sys.argv[2:5]); q=points(sys.argv[1],E-h,N-h,E+h,N+h); print(len(q),"points",list(q.point_format.dimension_names)); x,y,z=np.array(q.x),np.array(q.y),np.array(q.z); print("per m2",round(len(q)/(4*h*h),1),"z",z.min().round(2),z.max().round(2)); np.save(S+"/search/out/copc.npy",np.stack([x,y,z]+[np.array(q[k]).astype(float) for k in ("red","green","blue") if k in q.point_format.dimension_names]))
