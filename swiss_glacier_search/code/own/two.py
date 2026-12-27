"""two.py OUT.jpg "E,N" SIZE1,SIZE2 PX FULLID[:nrgb|rgb] ... : the same place in several files of the ORIGINAL photos (no reduction), one row per file: natural, strong colours at SIZE1, natural at SIZE2, infrared as red at SIZE1"""
import sys,json,numpy as np,cv2,rasterio; from rasterio.windows import from_bounds
K={k["id"]:k for k in json.load(open("/data/glacier_work/search/kry_all.json"))}; out=sys.argv[1]; E,N=map(float,sys.argv[2].split(",")); S=[float(v) for v in sys.argv[3].split(",")]; Z=int(sys.argv[4]); R=[]
for a in sys.argv[5:]:
    i,_,kind=a.partition(":"); q=[v for k,v in K.items() if i in k]
    for k in q:
        kd=kind or ("nrgb" if k.get("nrgb") else "rgb")
        if not k.get(kd): continue
        h=max(S)/2+2
        with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="4"), rasterio.open("/vsicurl/"+k[kd]) as d:
            b=d.bounds
            if not (b.left<E<b.right and b.bottom<N<b.top): print(k["id"],kd,"outside"); continue
            x=d.read(window=from_bounds(E-h,N-h,E+h,N+h,d.transform),boundless=True,fill_value=0).astype(np.float32); r=d.res[0]; ty=d.dtypes[0]
        if (x.max(0)>0).mean()<.05: print(k["id"],kd,"empty there"); continue
        if kd=="nrgb":
            if ty=="uint8": x=x[[3,0,1,2]]
            ir,rgb=x[0],np.dstack(x[1:4])
        else: ir,rgb=None,np.dstack(x[:3])
        ok=rgb.max(2)>0; n=int(6/r); c=rgb.shape[0]//2; g=np.median(rgb[max(0,c-n):c+n,max(0,c-n):c+n].reshape(-1,3),0); rgb=rgb*(118/g); y=np.log((rgb+3)/121); l=y.mean(2,keepdims=True); st=np.exp(np.clip(l*1.1,-1.6,1.1)+np.clip((y-l)*2.4,-1.2,1.2))*108
        def cut(v,z):
            s=Z/z; M=np.float32([[r*s,0,-(h-z/2)*s+.5*r*s-.5],[0,r*s,-(h-z/2)*s+.5*r*s-.5]]); return np.clip(cv2.warpAffine(np.float32(v),M,(Z,Z),flags=cv2.INTER_CUBIC),0,255).astype(np.uint8).copy()
        T=[(cut(rgb,S[0]),S[0],"natural"),(cut(st,S[0]),S[0],"strong")]+[(cut(rgb,z),z,"natural") for z in S[1:]]
        if ir is not None: T.insert(2,(cut(np.dstack([ir*118/np.median(ir[ok]),rgb[...,0],rgb[...,1]]),S[0]),S[0],"infrared as red"))
        for v,z,n_ in T: cv2.putText(v,f"{k['id'][4:]} {kd} {n_} {z:g} m",(6,16),0,.42,(255,0,255),1,cv2.LINE_AA); cv2.line(v,(Z-8-int(Z/z),Z-8),(Z-8,Z-8),(255,0,255),2)
        R.append(np.hstack([t[0] for t in T])); print(k["id"],kd,"res",r)
w=max(v.shape[1] for v in R); cv2.imwrite(out,np.vstack([np.pad(v,((0,4),(0,w-v.shape[1]),(0,0))) for v in R])[...,::-1],[1,91]); print(out)
