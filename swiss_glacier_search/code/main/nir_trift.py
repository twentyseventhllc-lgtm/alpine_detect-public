"""Colour of the yellow object against the rock beside it, in blue, green, red and near infrared (16 bit files of 2024 and 2025)."""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]
import numpy as np, cv2, rasterio
from kry import flights, read, opened
E,N=2670613.0,1169590.0
for f in flights(E,N):
    if not f["nrgb"]: continue
    r=opened(f["nrgb"]); print("==",f["id"],r.count,"bands",r.dtypes,[r.descriptions,r.colorinterp],"pixel",r.res,r.crs, "nodata",r.nodata, r.tags())
    d=read(f["nrgb"],E-4,N-4,E+4,N+4); a=d["img"].astype(float); print("   window",a.shape,"valid",d["valid"].mean(),"max per band",a.reshape(-1,a.shape[2]).max(0))
    np.save(f"{S}/search/look/nrgb_{f['id']}.npy",a); print("   E0,N1,res",d["E0"],d["N1"],d["res"])
