"""the yellow-brown patch of 2024/2025 next to other yellowish spots of the same flights: pictures side by side"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from ua25_zoom import cut
L=[("kry-2024-08-22t0842","rgb",2654808.0,1155252.7,"PATCH"),("kry-2024-08-22t0842","rgb",2654771.9,1155231.0,"other"),("kry-2024-08-22t0842","rgb",2654846.1,1155215.6,"other"),("kry-2024-08-22t0842","rgb",2654795.8,1155232.5,"other"),
   ("kry-2025-09-18t1102","rgb",2654825.7,1155269.3,"PATCH"),("kry-2025-09-18t1102","rgb",2654789.0,1155247.3,"other, moved with the ice"),("kry-2025-09-18t1102","rgb",2654863.0,1155231.8,"other, moved with the ice"),("kry-2025-09-18t1102","rgb",2654812.5,1155248.8,"other, moved with the ice")]
P=[cut(f,k,E,N,6,px=560,label=t) for f,k,E,N,t in L]
cv2.imwrite(S+"/search/look/ua25_yellow.jpg",np.vstack([np.hstack(P[i:i+4]) for i in (0,4)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
