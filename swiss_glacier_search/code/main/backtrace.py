"""backtrace.py: path of the ice backwards from the red pieces, with the public ITS_LIVE speed map (120 m, mean of many years) and, where I measured it, the shift between the flights of Aug 2023 and Aug 2024"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]
import numpy as np, rasterio, pandas as pd
from rasterio.warp import transform as tr
from rasterio.windows import from_bounds
B="/vsicurl/https://its-live-data.s3.us-west-2.amazonaws.com/velocity_mosaic/v2/static/cog/ITS_LIVE_velocity_120m_RGI11A_0000_v02_"
def patch(v,b): 
    r=rasterio.open(B+v+".tif"); w=from_bounds(*b,r.transform).round_offsets().round_lengths(); a=r.read(1,window=w).astype(float); a[(a==r.nodata)|(a<-30000)]=np.nan; return a,r.window_transform(w)
(x0,x1),(y0,y1)=tr("EPSG:2056","EPSG:32632",[2623800,2626800],[1086800,1090800]); b=(min(x0,x1),min(y0,y1),max(x0,x1),max(y0,y1))
D={}
for v in ("v","vx","vy","v_error","landice","count"):
    try: D[v],T=patch(v,b)
    except Exception as e: print("no",v,str(e)[:120])
print("grid",D["v"].shape); np.set_printoptions(linewidth=220,precision=0,suppress=True); print("speed m per year, north up"); print(np.round(D["v"]))
from scipy.ndimage import map_coordinates
def at(a,x,y): c=(x-T.c)/T.a-.5; r=(y-T.f)/T.e-.5; return float(map_coordinates(np.nan_to_num(a),[[r],[c]],order=1)[0])
for nm,(E,N) in dict(pieces=(2625000,1089850),above100=(2624950,1089750)).items():
    (x,),(y,)=tr("EPSG:2056","EPSG:32632",[E],[N]); print(nm,"map speed %.1f, vx %.1f vy %.1f, error %.1f"%tuple(at(D[k],x,y) for k in ("v","vx","vy","v_error")))
def back(E,N,years,dt=.25,scale=1.):
    (x,),(y,)=tr("EPSG:2056","EPSG:32632",[E],[N]); P=[(0,E,N,at(D["v"],x,y))]
    for i in range(1,int(years/dt)+1):
        u,w=at(D["vx"],x,y)*scale,at(D["vy"],x,y)*scale; xm,ym=x-u*dt/2,y-w*dt/2; u,w=at(D["vx"],xm,ym)*scale,at(D["vy"],xm,ym)*scale; x-=u*dt; y-=w*dt; (e,),(n,)=tr("EPSG:32632","EPSG:2056",[x],[y]); P.append((i*dt,e,n,at(D["v"],x,y)))
    return pd.DataFrame(P,columns=["years","E","N","v"])
if __name__=="__main__":
    for e,n in ((2624990,1089845),(2625010,1089862)):
        p=back(e,n,120); print("from",e,n); print(p.iloc[::20].round(0).to_string(index=False))
