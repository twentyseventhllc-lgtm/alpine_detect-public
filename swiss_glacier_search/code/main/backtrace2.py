"""backtrace2.py: how long did the ice take from below the north face of the Breithorn to the place of the red pieces? Surface speeds: ITS_LIVE map for the icefall and the basin, my own shifts Aug 2023 to Aug 2024 for the foot.
The map mixes ice and rock at the edges (its cells are 120 m), so along the centre line the larger of the values within 90 m is taken as the upper estimate and the median as the lower one."""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]
import numpy as np, rasterio
from rasterio.warp import transform as tr
from backtrace import D, T, at
def v_at(E,N,q):
    P=[(E+dx,N+dy) for dx in (-90,-45,0,45,90) for dy in (-90,-45,0,45,90)]; xs,ys=tr("EPSG:2056","EPSG:32632",[p[0] for p in P],[p[1] for p in P]); v=np.array([at(D["v"],x,y) for x,y in zip(xs,ys)]); return np.percentile(v,q)
# centre line read off the 2023 photo: foot of the icefall -> icefall -> basin under the north face
line=[(2625000,1089850),(2624930,1089740),(2624830,1089600),(2624760,1089400),(2624760,1089200),(2624800,1089000),(2624880,1088800),(2624960,1088600),(2625060,1088400),(2625160,1088200),(2625240,1088000),(2625300,1087800),(2625320,1087650)]
own={0:24.,1:28.}   # m per year measured between the flights at the foot
for q,nm in ((50,"slow"),(90,"fast")):
    t=0; print("--",nm); prev=None
    for i in range(len(line)-1):
        a,b=line[i],line[i+1]; L=np.hypot(b[0]-a[0],b[1]-a[1]); m=((a[0]+b[0])/2,(a[1]+b[1])/2); v=own.get(i) or v_at(*m,q); t+=L/max(v,1); print(f"   {b[0]} {b[1]}: {L:.0f} m at {v:.0f} m/yr, {t:.0f} years back")
