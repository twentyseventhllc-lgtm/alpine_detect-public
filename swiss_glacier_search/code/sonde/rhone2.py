import sys; sys.path.insert(0,"."); from see import *
E,N=2672879.95,1159541.07; T=[]
for s,px,l in ((8,640,"Rhone glacier, 16 Jul 2022, 8 m"),(30,640,"30 m"),(150,640,"150 m"),(700,640,"700 m")): T.append(crop("2022-07-16t100",E,N,s,px,l,cross=True))
cv2.imwrite("pic/rhone2.jpg",np.vstack([np.hstack(T[:2]),np.hstack(T[2:])])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
for f in [k for k in K if k.startswith("kry-2022-07-16t100")]: print(f,K[f].get("res"),{k:bool(v) for k,v in K[f].items() if k in("rgb","nir","dsm")})
