import json,zlib,urllib.request,datetime,numpy as np,rasterio
from rasterio.transform import from_origin
U="https://zenodo.org/api/records/6675912/files/level_9_EXTENDED-1931_dem-dem_1931_interpolated.tif/content"; I=json.load(open("/private/tmp/claude-501/s/036334935782/scratchpad/ale/idx.json")); n=0; NT=55
c0,c1=int((636000-550000)/20//256),int((652000-550000)/20//256); r0,r1=int((236000-159000)/20//256),int((236000-137000)/20//256); G=np.full(((r1-r0+1)*256,(c1-c0+1)*256),np.nan,np.float32)
print("tuiles",(r1-r0+1)*(c1-c0+1),"Mo",sum(I["cnt"][r*NT+c] for r in range(r0,r1+1) for c in range(c0,c1+1))/1e6,flush=True)
for r in range(r0,r1+1):
    for c in range(c0,c1+1):
        k=r*NT+c; a,m=I["off"][k],I["cnt"][k]
        if m==0: continue
        b=urllib.request.urlopen(urllib.request.Request(U,headers={"User-Agent":"python-urllib-range-reader","Range":f"bytes={a}-{a+m-1}"}),timeout=120).read(); n+=len(b)
        x=np.frombuffer(zlib.decompress(b),np.uint8).reshape(256,1024); x=np.cumsum(x,1,dtype=np.uint8).reshape(256,4,256)      # prédicteur 3 : différences d'octets, octets de poids fort d'abord
        G[(r-r0)*256:(r-r0+1)*256,(c-c0)*256:(c-c0+1)*256]=np.ascontiguousarray(x[:,::-1].transpose(0,2,1)).view("<f4")[...,0]
G[G<-1000]=np.nan; t=from_origin(2550000+c0*5120,1236000-r0*5120,20,20)
with rasterio.open("data/aletsch/dem_1931_mannerfelt2022.tif","w",driver="GTiff",height=G.shape[0],width=G.shape[1],count=1,dtype="float32",crs="EPSG:2056",transform=t,nodata=np.nan,compress="deflate") as o: o.write(G,1)
open("data/download_ledger.csv","a").write(f"zenodo_6675912_dem_1931_fenetre_aletsch,{n+17836},{datetime.datetime.now().isoformat(timespec='seconds')}\n"); print("octets",n,np.nanmin(G),np.nanmax(G),np.isnan(G).mean())
with rasterio.open("data/aletsch/B36-26_SwissALTI3D_r2019.tif") as s, rasterio.open("data/aletsch/dem_1931_mannerfelt2022.tif") as q:
    for nom,e,no in (("x2012",2648218,1146353),("x1926",2639859,1148592),("P3",2641833,1154793),("Konkordia",2645300,1150000)): print(nom,"1931",[float(v[0]) for v in q.sample([(e,no)])],"2017",[float(v[0]) for v in s.sample([(e,no)])])
