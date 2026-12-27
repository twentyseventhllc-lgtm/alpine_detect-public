"""redspots.py E N HALF OUT.jpg FLIGHT[:nrgb|rgb] ... [hue=red|blue|any] [top=14]: strongest coloured spots within HALF metres on ORIGINAL photos of other flights (to find a thing again that moved with the ice); one row per flight, 3 m crops with offset dE/dN"""
import sys,json,os,numpy as np,cv2; os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",CPL_VSIL_CURL_ALLOWED_EXTENSIONS=".tif",GDAL_HTTP_MULTIRANGE="YES",GDAL_HTTP_MAX_RETRY="4"); import rasterio; from rasterio.windows import from_bounds
A=[a for a in sys.argv[1:] if "=" not in a]; O=dict(a.split("=",1) for a in sys.argv[1:] if "=" in a); E,N,H=map(float,A[:3]); out=A[3]; top=int(O.get("top",14)); hue=O.get("hue","red")
K=json.load(open("/data/glacier_work/search/kry_all.json")); rows=[]
for f in A[4:]:
    f,_,kind=f.partition(":")
    for q in [k for k in K if f in k["id"]]:
        for kd in ([kind] if kind else (["nrgb"] if q.get("nrgb") else ["rgb"])):
            if not q.get(kd): continue
            try:
                with rasterio.open("/vsicurl/"+q[kd]) as d:
                    b=d.bounds
                    if not(b.left<E<b.right and b.bottom<N<b.top): continue
                    r=d.res[0]; x=d.read(window=from_bounds(E-H,N-H,E+H,N+H,d.transform),boundless=True,fill_value=0).astype(np.float32); ty=d.dtypes[0]
            except Exception as ex: print(q["id"],"ERR",ex); continue
            v=x.max(0)>0
            if v.mean()<.05: continue
            if x.shape[0]==4: nir,rgb=(x[3],x[:3]) if ty=="uint8" else (x[0],x[1:4])
            else: nir,rgb=None,x[:3]
            raw=rgb.copy(); g=np.stack([cv2.GaussianBlur(c,(0,0),1.) for c in rgb])+(8 if ty=="uint8" else 300); L=np.log(g)
            rg,bg=L[0]-L[1],L[2]-L[1]; bl=lambda c: cv2.resize(cv2.medianBlur((np.clip((cv2.resize(c,None,fx=.1,fy=.1,interpolation=cv2.INTER_AREA)+1)*127,0,255)).astype(np.uint8),21).astype(np.float32),(c.shape[1],c.shape[0]))/127-1
            Dr,Db=rg-bl(rg),bg-bl(bg); s=dict(red=Dr-.3*np.abs(np.minimum(Db,0)),blue=Db,any=np.abs(Dr)+np.abs(Db))[hue]; s=np.where(v,s,-9); s=cv2.GaussianBlur(s,(0,0),1.2); sel=[]; t=s.copy(); w=int(1.2/r)
            for _ in range(top):
                y,c=np.unravel_index(t.argmax(),t.shape); sel.append((y,c,t[y,c])); t[max(0,y-w):y+w+1,max(0,c-w):c+w+1]=-9
            rgb=rgb/np.array([max(float(np.median(c[v])),1.) for c in rgb])[:,None,None]*100; lum=rgb.mean(0); lo,hi=np.percentile(lum[v],[1,99.5]); im=np.clip((rgb-lo*.7)/(hi-lo*.7),0,1)**.75*255; im=np.transpose(im,(1,2,0)).astype(np.uint8)[...,::-1]; R=[]; h=int(round(1.5/r))
            for y,c,z in sel:
                p=cv2.copyMakeBorder(im,h,h,h,h,cv2.BORDER_CONSTANT)[y:y+2*h+1,c:c+2*h+1]; p=cv2.resize(p,(150,150),interpolation=cv2.INTER_CUBIC); dE,dN=(c+.5)*r-H,H-(y+.5)*r; ir=""
                if nir is not None:
                    q2=lambda m: m[max(0,y-1):y+2,max(0,c-1):c+2].mean(); a0=q2(nir)/max((q2(raw[0])+q2(raw[1]))/2,1); yy,xx=slice(max(0,y-30),y+31),slice(max(0,c-30),c+31); ir=" ir%.2f"%(a0/np.median(nir[yy,xx]/np.maximum((raw[0][yy,xx]+raw[1][yy,xx])/2,1)))
                cv2.putText(p,"%+.0f %+.0f"%(dE,dN),(2,12),0,.4,(0,255,255),1,cv2.LINE_AA); cv2.putText(p,"%.2f%s"%(z,ir),(2,146),0,.36,(0,255,255),1,cv2.LINE_AA); R.append(p)
            h_=np.full((16,150*top,3),235,np.uint8); cv2.putText(h_,q["id"]+" "+kd,(4,12),0,.42,(0,0,0),1,cv2.LINE_AA); rows+= [h_,np.hstack(R)]; print(q["id"],kd,"ok",round(float(v.mean()),2),flush=True)
if rows: cv2.imwrite(out,np.vstack(rows),[1,90]); print(out,np.vstack(rows).shape)
