"""The red thing with yellow bits on the Finsteraar arm, 18 Sept 2025: all pictures of that day (colour and near infrared), enlarged"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2, datetime as dt
from kry import items, read
from kscan import rgb8
from strips import sun
E,N=2654826.3,1155270.6; P=[]
for f in items(E-200,N-200,E+200,N+200):
    if not f["id"].startswith("kry-2025"): continue
    for k in ("rgb","nrgb"):
        if not f[k]: continue
        d=read(f[k],E-6,N-6,E+6,N+6)
        if d["valid"].mean()<.5: print(f["id"],k,"no picture here"); continue
        im=d["img"]; print(f["id"],k,im.shape,im.dtype,d["res"],"range",[int(np.percentile(im[...,c],50)) for c in range(im.shape[2])])
        a=rgb8(f,d) if im.dtype!=np.uint8 else im[...,:3]; L=[("colour",a)]
        if k=="nrgb":
            x=im.astype(np.float32); s=np.clip(x[...,[0,1,2]]/np.percentile(x[...,[0,1,2]],99.5,axis=(0,1))*255,0,255).astype(np.uint8); L.append(("NIR,R,G as RGB",s)); nd=(x[...,0]-x[...,1])/(x[...,0]+x[...,1]+1); L.append(("vegetation index",cv2.applyColorMap((np.clip((nd+.4)/.8,0,1)*255).astype(np.uint8),cv2.COLORMAP_JET)[...,::-1]))
        for t,b in L:
            g=np.clip((b.astype(np.float32)-b.min())*1.25,0,255).astype(np.uint8) if t=="colour" else b
            q=cv2.resize(g,(720,720),interpolation=cv2.INTER_CUBIC if t=="colour" else cv2.INTER_NEAREST); cv2.rectangle(q,(0,0),(420,24),(255,255,255),-1); cv2.putText(q,f"{f['id'][4:19]} {k} {t}",(4,17),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1,cv2.LINE_AA); u=720/12.; cv2.line(q,(20,700),(20+int(u),700),(255,255,0),3); cv2.putText(q,"1 m",(26+int(u),704),cv2.FONT_HERSHEY_SIMPLEX,.5,(255,255,0),1,cv2.LINE_AA); P.append(q)
while len(P)%3: P.append(np.full((720,720,3),255,np.uint8))
cv2.imwrite(S+"/search/look/ua25_detail.jpg",np.vstack([np.hstack(P[i:i+3]) for i in range(0,len(P),3)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93]); print(len(P))
for h in ((11,2),(11,10),(11,18),(10,46)): e,a=sun(E,N,dt.datetime(2025,9,18,*h)); print(h,"sun",round(e,1),"shadow towards",round((a+180)%360,1))
