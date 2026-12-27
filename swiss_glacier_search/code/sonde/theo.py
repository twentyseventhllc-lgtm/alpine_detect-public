import sys; sys.path.insert(0,"."); from see import *; import json
E,N=2622499.1,1089798.6; R=[]; T=[]
for k in sorted(K):
    if not (k.startswith("kry-") and K[k]["rgb"] and K[k].get("geometry")): continue
    from shapely.geometry import shape,Point
    try: g=shape(K[k]["geometry"])
    except Exception: continue
    from pyproj import Transformer
    if "TT" not in globals(): TT=Transformer.from_crs(2056,4326,always_xy=True); P=Point(*TT.transform(E,N))
    if g.contains(P): T.append(k)
print(T)
for k in T:
    d=fastread.read(K[k]["rgb"],E-3,N-3,E+3,N+3,conns=4); print(k,round(float(d["valid"].mean()),2),d["res"])
row=[crop("2025-09-06t104",E,N,s,420,f"6 Sep 2025, {s} m",cross=s>10) for s in (5,16,60)]
cv2.imwrite("pic/theo_now.jpg",np.hstack(row)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
