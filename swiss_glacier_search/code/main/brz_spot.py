"""one fixed coordinate at the Breithorn on every photo, at 6 m and 30 m"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from brz_all import cut
E,N=float(sys.argv[1]),float(sys.argv[2]); out=sys.argv[3]
F=["kry-2018-09-11t11280000","kry-2021-08-14t10490000","kry-2023-08-21t09070000","std2023","kry-2024-08-20t10560000","kry-2025-09-06t10400000"]
rows=[]
for s in (6,30):
    r=[]
    for f in F:
        try: im=cut(f,E,N,s,460,f"{f[4:14] if f!='std2023' else '2023-09-07'}  {s} m")
        except Exception as e: im=np.full((460,460,3),255,np.uint8); cv2.putText(im,str(e)[:50],(5,200),cv2.FONT_HERSHEY_SIMPLEX,.4,(0,0,0),1)
        c=230; cv2.line(im,(c-40,c),(c-14,c),(255,0,255),1); cv2.line(im,(c+14,c),(c+40,c),(255,0,255),1); cv2.line(im,(c,c-40),(c,c-14),(255,0,255),1); cv2.line(im,(c,c+14),(c,c+40),(255,0,255),1); r.append(im)
    rows.append(np.hstack(r))
cv2.imwrite(out,np.vstack(rows),[cv2.IMWRITE_JPEG_QUALITY,92]); print("ok",out)
