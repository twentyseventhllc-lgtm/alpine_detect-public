"""irr.py E N FLIGHT OUT.jpg [SIZE=6]: original infrared file: natural, strong, infrared as red, map of infrared/mean(R,G) relative to surroundings (white=1, red>1.3, blue<.8) with the numbers of the 5x5 middle and of the most different patch"""
import sys,json,numpy as np,cv2,rasterio; from rasterio.windows import from_bounds
E,N=map(float,sys.argv[1:3]); fl=sys.argv[3]; out=sys.argv[4]; z=float(sys.argv[5]) if len(sys.argv)>5 else 6.; Z=460
K={k["id"]:k for k in json.load(open("/data/glacier_work/search/kry_all.json"))}; C=[v for i,v in K.items() if i.startswith("kry-"+fl) and v.get("nrgb")]; R=[]
for k in C:
    h=12
    with rasterio.Env(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",GDAL_HTTP_MAX_RETRY="4"), rasterio.open("/vsicurl/"+k["nrgb"]) as d:
        b=d.bounds
        if not (b.left<E<b.right and b.bottom<N<b.top): continue
        x=d.read(window=from_bounds(E-h,N-h,E+h,N+h,d.transform),boundless=True,fill_value=0).astype(np.float32); r=d.res[0]; ty=d.dtypes[0]
    if (x.max(0)>0).mean()<.3: continue
    if ty=="uint8": x=x[[3,0,1,2]]
    ir,rd,gr,bl=x; sm=lambda a: cv2.GaussianBlur(a,(0,0),.7); m=(rd+gr)/2+1; q=sm(ir)/sm(m); ok=x.max(0)>0; q=q/np.median(q[ok]); rgb=np.dstack([rd,gr,bl]); g=np.median(rgb[ok],0); rgb=rgb*(118/g); fc=np.dstack([ir*118/np.median(ir[ok]),rgb[...,0],rgb[...,1]])
    y=np.log((rgb+3)/121); l=y.mean(2,keepdims=True); st=np.exp(np.clip(l*1.1,-1.6,1.1)+np.clip((y-l)*2.4,-1.2,1.2))*108; t=np.clip(np.log(q)/np.log(1.8),-1,1); mp=np.dstack([np.where(t>0,255,255*(1+t)),255*(1-np.abs(t)),np.where(t<0,255,255*(1-t))])
    s=Z/z; M=np.float32([[r*s,0,-(h-z/2)*s+.5*r*s-.5],[0,r*s,-(h-z/2)*s+.5*r*s-.5]]); T=[np.clip(cv2.warpAffine(np.float32(v),M,(Z,Z),flags=cv2.INTER_CUBIC),0,255).astype(np.uint8).copy() for v in (rgb,st,fc,mp)]
    for v,n in zip(T,("natural","strong","infrared as red","infrared / (red+green)")): cv2.putText(v,n+" "+k["id"][4:17],(6,18),0,.45,(255,0,255),1,cv2.LINE_AA); cv2.line(v,(Z-8-int(s),Z-8),(Z-8,Z-8),(255,0,255),2)
    R.append(np.hstack(T)); c=q.shape[0]//2; w=q[c-2:c+3,c-2:c+3]; B=rgb[c-2:c+3,c-2:c+3].reshape(-1,3).mean(0); j=int(1/r); a=q[c-j:c+j+1,c-j:c+j+1]; p=np.unravel_index(a.argmax(),a.shape)
    print(k["id"],"ratio middle %.2f"%w.mean(),"colour R,G,B (ground=118):",B.round(),"highest within 1 m %.2f at dx %.1f dy %.1f"%(a.max(),(p[1]-j)*r,(j-p[0])*r),"noise of ground %.2f"%np.std(q[ok]))
cv2.imwrite(out,np.vstack(R)[...,::-1],[1,90]); print(out)
