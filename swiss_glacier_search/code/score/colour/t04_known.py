"""t04_known.py: fetch 40 m patches round the known things (once) and show their colours against the surroundings"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,json; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,cv2; cv2.setNumThreads(1); import fastread
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}; O=S+"/search/score/colour/out/"
KN=[("brz_A",2624976.95,1089825.3,"kry-2025-09-06t10480000","nrgb"),("brz_C1",2625053.0,1089902.3,"kry-2025-09-06t10480000","nrgb"),("brz_C3",2625033.5,1089879.6,"kry-2025-09-06t10480000","nrgb"),
    ("ua24_red",2656000.07,1159405.15,"kry-2024-08-22t08560000","rgb"),("red22",2672879.95,1159541.07,"kry-2022-07-16t10000000","rgb"),("theodul_orange",2622499.1,1089798.6,"kry-2025-09-06t10480000","nrgb"),
    ("finster_red",2654826.5,1155271.9,"kry-2025-09-18t11020000","nrgb"),("finster_red_rgb",2654826.5,1155271.9,"kry-2025-09-18t11020000","rgb"),("finster_red_b",2654826.5,1155271.9,"kry-2025-09-18t11100000","nrgb"),
    ("findel_red",2631458.6,1095602.6,"kry-2025-09-19t10230000","nrgb"),("findel_red_rgb",2631458.6,1095602.6,"kry-2025-09-19t10230000","rgb"),("findel_red_b",2631458.6,1095602.6,"kry-2025-09-19t11030000","nrgb"),("findel_red_c",2631458.6,1095602.6,"kry-2025-09-19t11130000","nrgb"),
    ("party",2622600.2,1090003.6,"kry-2025-09-06t10480000","nrgb"),("party_b",2622600.2,1090003.6,"kry-2025-09-06t10400000","nrgb"),("party_b_rgb",2622600.2,1090003.6,"kry-2025-09-06t10400000","rgb")]
def patch(n,E,N,fid,kind,h=30.):
    f=O+f"known_{n}.npz"
    if not os.path.exists(f):
        d=fastread.read(K[fid][kind],E-h,N-h,E+h,N+h,conns=4); np.savez(f,img=d["img"],valid=d["valid"],res=d["res"],E0=d["E0"],N1=d["N1"])
    z=np.load(f); return dict(img=z["img"],valid=z["valid"],res=float(z["res"]),E0=float(z["E0"]),N1=float(z["N1"]))
def view(d,E,N,size,px,kind):
    x=d["img"].astype(np.float32); x=x[...,1:4] if kind=="nrgb" else x[...,:3]; g=x[d["valid"]]; med=np.maximum(np.median(g,0),1); c=255*(np.clip(x/med*105,0,420)/420)**.62; s=px/size; r=d["res"]
    M=np.float32([[r*s,0,(d["E0"]-(E-size/2))*s],[0,r*s,((N+size/2)-d["N1"])*s]]); M[:,2]+=.5*r*s-.5; return np.clip(cv2.warpAffine(c,M,(px,px),flags=cv2.INTER_CUBIC),0,255).astype(np.uint8)
if __name__=="__main__":
    T=[]
    for n,E,N,fid,kind in KN:
        try: d=patch(n,E,N,fid,kind)
        except Exception as x: print(n,"ERR",str(x)[:100]); continue
        print(n,fid,kind,d["img"].shape,d["img"].dtype,"res",d["res"],"valid",round(float(d["valid"].mean()),2),flush=True)
        if not d["valid"].any(): T.append(np.full((300,600,3),255,np.uint8)); continue
        t=np.hstack([view(d,E,N,24,300,kind),view(d,E,N,5,300,kind)]); t=np.ascontiguousarray(t); cv2.putText(t,n,(6,16),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1,cv2.LINE_AA); T.append(t)
    while len(T)%3: T.append(np.full((300,600,3),255,np.uint8))
    cv2.imwrite(S+"/search/score/colour/look/known.jpg",np.vstack([np.hstack(T[i:i+3]) for i in range(0,len(T),3)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
