"""check_places.py TAG [n=60]: are the places right? Reads the tile again by a second way (rasterio on the address of the tile, its own georeference) round each reviewed thing and looks for the best shift against the stored crop"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; O="/data/glacier_work/search/stdphoto"; sys.path.insert(0,O); import numpy as np,cv2,pandas as pd,rasterio; from rasterio.windows import from_bounds; from std import href; import stdsweep
tag=sys.argv[1]; n=int((sys.argv+["n=60"])[2].split("=")[1]) if len(sys.argv)>2 else 60; A=pd.read_csv(f"{O}/out/{tag}.csv"); A=A[A.review==1].sample(frac=1,random_state=1)[:n]; R=[]
os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif")
for r in A.itertuples():
    y,u=href(int(r.E)//1000,int(r.N)//1000); c=stdsweep.crop(tag,r.E,r.N); w=3.2
    if min(r.E%1000,r.N%1000,1000-r.E%1000,1000-r.N%1000)<12: continue
    with rasterio.open(u) as d: a=d.read([1,2,3],window=from_bounds(r.E-w,r.N-w,r.E+w,r.N+w,d.transform),out_shape=(3,64,64)).transpose(1,2,0); assert d.crs.to_epsg() in (2056,None)
    m=cv2.matchTemplate(cv2.cvtColor(np.ascontiguousarray(c),cv2.COLOR_RGB2GRAY),cv2.cvtColor(np.ascontiguousarray(a),cv2.COLOR_RGB2GRAY),cv2.TM_CCOEFF_NORMED); _,v,_,(x0,y0)=cv2.minMaxLoc(m); R.append((r.E,r.N,str(r.photo),y,(x0+32-80)*.1,(y0+32-80)*.1,round(v,3)))
R=pd.DataFrame(R,columns="E,N,photo,tile_year,dx,dy,like".split(",")); print(len(R),"places; shift in m: largest",R[["dx","dy"]].abs().max().round(2).to_dict(),"; likeness smallest",R.like.min(),"; same year",(R.photo.str[:4]==R.tile_year.astype(str)).all())
