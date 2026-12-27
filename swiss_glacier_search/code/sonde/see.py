import os; os.environ.update(OMP_NUM_THREADS="1")
import sys,json; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/search/sonde"]; sys.dont_write_bytecode=True
import cv2; cv2.setNumThreads(1); import numpy as np,fastread; from kry import tile
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
def crop(pref,E,N,size,px,label,marks=(),cross=True,kind="rgb"):
    f=next(k for k in K if k.startswith("kry-"+pref) and K[k][kind]); 
    for f in [k for k in K if k.startswith("kry-"+pref) and K[k][kind]]:
        d=fastread.read(K[f][kind],E-size/2-.5,N-size/2-.5,E+size/2+.5,N+size/2+.5,conns=6)
        if d["valid"].mean()>.3: break
    return tile(d,E,N,size,px,label,cross=cross,marks=marks)
if __name__=="__main__":
    R=[]
    for size in (4,12,60): R.append(np.hstack([crop("2022-07-16t100",2672879.95,1159541.07,size,520,f"Rhone 16 Jul 2022, {size} m",cross=size>4),crop("2024-08-22t085",2656000.07,1159405.15,size,520,f"Unteraar 22 Aug 2024, {size} m",cross=size>4)]))
    cv2.imwrite("pic/two.jpg",np.vstack(R)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
