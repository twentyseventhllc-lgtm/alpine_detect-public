"""icespeed.py: yearly ice shift (dE, dN in m) at a point from the public ITS_LIVE map"""
import numpy as np, rasterio
from rasterio.warp import transform as tr
B="/vsicurl/https://its-live-data.s3.us-west-2.amazonaws.com/velocity_mosaic/v2/static/cog/ITS_LIVE_velocity_120m_RGI11A_0000_v02_"
def speed(E,N):
    (x,),(y,)=tr("EPSG:2056","EPSG:32632",[E],[N]); r=[]
    for v in ("vx","vy","v","v_error"):
        d=rasterio.open(B+v+".tif"); a=[s for s in d.sample([(x,y),(x+60,y),(x-60,y),(x,y+60),(x,y-60)])]; r.append([float(q[0]) for q in a])
    vx,vy=np.median(r[0]),np.median(r[1]); (e,),(n,)=tr("EPSG:32632","EPSG:2056",[x+vx],[y+vy]); return dict(dE=e-E,dN=n-N,v=np.median(r[2]),around=np.round(r[2],1).tolist(),error=r[3][0])
if __name__=="__main__":
    import sys; print(speed(float(sys.argv[1]),float(sys.argv[2])))
