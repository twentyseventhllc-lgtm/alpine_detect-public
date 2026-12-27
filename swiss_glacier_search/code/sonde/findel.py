import sys; sys.path.insert(0,"."); from see import *
E,N=2631458.6,1095602.6; P=[]; days=sorted({k[4:17] for k in K if K[k].get("rgb")})
import json
A=[x for x in days if x[:4] in("2023","2024","2025","2026")]
print(len(A))
for d in ("2025-09-19t",):
    for k in sorted(k for k in K if k.startswith("kry-"+d) and K[k]["rgb"]):
        try:
            c=crop(k[4:],E,N,8,460,k[4:20]); w=crop(k[4:],E,N,40,460,k[4:20]); P+= [w,c]
        except Exception as x: print(k,str(x)[:80])
if P: cv2.imwrite("pic/findel25.jpg",np.hstack(P[:4])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92]); print("ok",len(P))
