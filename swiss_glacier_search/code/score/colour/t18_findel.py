import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]
import numpy as np,cv2,pandas as pd; from t04_known import patch,view; from colscan import colscan,judge
E,N=2631458.6,1095602.6; T=[]; pd.set_option("display.width",230)
for n,fid,kind in (("findel_0906n","kry-2025-09-06t11160000","nrgb"),("findel_0906r","kry-2025-09-06t11160000","rgb"),("findel_red_c","kry-2025-09-19t11130000","nrgb"),("findel_red_rgb","kry-2025-09-19t10230000","rgb")):
    d=patch(n,E,N,fid,kind); print(n,round(float(d["valid"].mean()),2)); t=np.ascontiguousarray(np.hstack([view(d,E,N,24,330,kind),view(d,E,N,7,330,kind)])); cv2.putText(t,n,(6,16),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1,cv2.LINE_AA); T.append(t)
    A=colscan(d,"NRGB" if kind=="nrgb" else "RGB",E-30,N-30,E+30,N+30,fid); q=A[np.hypot(A.E-E,A.N-N)<5].sort_values("s",ascending=False).head(4); print(q[["E","N","area","s","z","hue","cls","net","R","G","B","bright"]].to_string(index=False))
cv2.imwrite(S+"/search/score/colour/look/findel.jpg",np.vstack([np.hstack(T[:2]),np.hstack(T[2:])])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
