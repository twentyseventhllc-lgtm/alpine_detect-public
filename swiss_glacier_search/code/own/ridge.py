"""ridge.py E N HALF STEP : heights on a grid round a place (swisstopo height service), slope, direction of fall"""
import sys,json,urllib.request,urllib.parse,numpy as np
from concurrent.futures import ThreadPoolExecutor
E,N,H,S=map(float,sys.argv[1:5]); ax=np.arange(-H,H+1e-6,S)
def h(p):
    u="https://api3.geo.admin.ch/rest/services/height?"+urllib.parse.urlencode({"easting":p[0],"northing":p[1],"sr":2056})
    for _ in range(4):
        try: return float(json.load(urllib.request.urlopen(u,timeout=20))["height"])
        except Exception as e: err=e
    return np.nan
P=[(E+x,N+y) for y in ax[::-1] for x in ax]
with ThreadPoolExecutor(8) as ex: Z=np.array(list(ex.map(h,P))).reshape(len(ax),len(ax))
np.set_printoptions(suppress=True,linewidth=230); print("columns dE:",ax.round(1)); 
for i,y in enumerate(ax[::-1]): print("dN %+7.1f"%y,Z[i].round(1))
gy,gx=np.gradient(Z,S); c=len(ax)//2; gx0,gy0=gx[c,c],-gy[c,c]; sl=np.degrees(np.arctan(np.hypot(gx0,gy0))); print("slope %.0f deg, falls towards %.0f deg (0=N,90=E)"%(sl,np.degrees(np.arctan2(-gx0,-gy0))%360))
