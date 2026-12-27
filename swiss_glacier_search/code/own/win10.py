"""win10.py OUT.jpg PX "E,N,HALF,FLIGHT_ID[:nrgb]" ... : natural | strong colour of any glacier flight (rgb mosaic), original file only; 4 per row"""
import sys,json; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; import numpy as np,cv2,fastread
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}; Z=int(sys.argv[2]); T=[]
for a in sys.argv[3:]:
    p=a.split(","); E,N,H=map(float,p[:3]); f=p[3].split(":"); k=K[f[0]]; h=k["nrgb" if len(f)>1 else "rgb"]
    try: d=fastread.read(h,E-H,N-H,E+H,N+H,conns=4); x=d["img"][...,:3].astype(np.float32)
    except Exception as e: print(a,"failed",repr(e)[:80]); x=np.zeros((20,20,3),np.float32)
    if x.max()>255: x=x/x.max()*255
    w=x.reshape(-1,3); w=w[w.max(1)>6]; md=np.maximum(np.median(w,0),1) if len(w) else np.ones(3); m=max(md.mean(),8.); n=np.clip(x*(118/m),0,255); y=np.log((x+4)/(md+4)); l=y.mean(2,keepdims=True); s=np.exp(np.clip(l*1.1,-1.6,1.1)+np.clip((y-l)*2.4,-1.2,1.2))*108
    R=lambda b: cv2.resize(np.clip(b,0,255).astype(np.uint8),(Z,Z),interpolation=cv2.INTER_CUBIC); im=np.hstack([R(n),np.zeros((Z,3,3),np.uint8),R(s)]); hh=np.full((18,im.shape[1],3),235,np.uint8); cv2.putText(hh,f"{E:.1f}/{N:.1f} {f[0][4:14]} {2*H:.0f} m  {x.shape[1]} px",(3,13),0,.45,(0,0,0),1,cv2.LINE_AA); c=im.copy(); L=int(Z/(2*H)); cv2.line(c,(Z-8-L,Z-8),(Z-8,Z-8),(255,0,255),2); T.append(cv2.copyMakeBorder(np.vstack([hh,c]),0,3,0,6,cv2.BORDER_CONSTANT))
T+=[np.zeros_like(T[0])]*((-len(T))%2); cv2.imwrite(sys.argv[1],np.vstack([np.hstack(T[j:j+2]) for j in range(0,len(T),2)])[...,::-1],[1,92]); print("ok",len(T))
