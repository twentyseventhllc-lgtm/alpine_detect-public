"""split25.py: side(E,N) of the lower left corner of a 200 m cell: 'test', 'train' or 'none'. Blocks of 5 km that split.py knows keep their side; the 219 blocks with ice that no glacier flight touches are drawn once by a fixed random number: every fourth one is test ground."""
import sys,zlib; S="/data/glacier_work"; sys.path.insert(0,S+"/search/net/model"); from split import side as side0,B,near
def side(E,N,size=200.):
    k=(int(E)//5000,int(N)//5000)
    if k in B: return side0(E,N,size)
    return "test" if zlib.crc32(f"b25_{k[0]}_{k[1]}".encode())%4==0 else "train"
