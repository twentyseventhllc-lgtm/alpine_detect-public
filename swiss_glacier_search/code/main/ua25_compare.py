"""colour in four bands (near infrared, red, green, blue) of the red thing of 18 Sept 2025 against people, painted marks, rusty stones and plants of the same day; every value divided by that of plain grey stones or ice around it"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2, pandas as pd
from kry import items, read
C=[("RED THING on ice","1102",2654826.4,1155271.9,"r"),("yellow bits beside it (S)","1102",2654827.0,1155269.0,"y"),("yellow bits beside it (SW)","1102",2654825.7,1155268.2,"y"),("brown patch beside it","1102",2654825.2,1155269.7,"y"),
 ("red disc, forefield","1016",2662520.2,1157494.5,"r"),("red bush","1016",2662452.5,1157496.7,"r"),("small red + shadow, forefield","1016",2663210.1,1157709.3,"r"),("person on the debris (10:46)","1046",2658694.0,1157883.0,"r"),("hut terrace, red","1102",2660063.0,1157941.0,"r"),("red vein in rock","1102",2654232.1,1155516.4,"r"),
 ("rusty boulder 1.2 m","1016",2657122.0,1157585.0,"y"),("reddish boulder","1118",2655582.0,1154330.0,"r"),("rusty stone","1102",2658491.0,1157342.0,"y")]
R=[];P=[]
for nm,t,E,N,kind in C:
    F=[f for f in items(E-60,N-60,E+60,N+60) if f["id"].startswith("kry-2025-09-18t"+t) and f["nrgb"]]
    if not F: print(nm,"no flight"); continue
    d=read(F[0]["nrgb"],E-4,N-4,E+4,N+4); x=d["img"].astype(np.float32); r=d["res"]
    if d["valid"].mean()<.5: print(nm,"empty"); continue
    x=cv2.GaussianBlur(x,(0,0),.7); L=x.sum(2); bg=np.median(x.reshape(-1,4),0); Y,X=np.mgrid[:x.shape[0],:x.shape[1]]; dist=np.hypot((d["E0"]+(X+.5)*r)-E,(d["N1"]-(Y+.5)*r)-N)
    q=x/bg; s=q[...,1]/q[...,2]                       # red over green against the surroundings
    near=dist<1.0; th=max(1.10,np.percentile(s[near],80)); m=near&(s>=th)&(q[...,1]>.35)
    v=np.array([x[...,i][m].mean() for i in range(4)])/bg; R.append(dict(thing=nm,px=int(m.sum()),NIR=v[0],R=v[1],G=v[2],B=v[3],R_G=v[1]/v[2],G_B=v[2]/v[3],NIR_R=v[0]/v[1],NIR_G=v[0]/v[2],bg_NIR_R=bg[0]/bg[1]))
    g=np.clip(x[...,[1,2,3]]/np.percentile(x[...,[1,2,3]],99.3,axis=(0,1))*255,0,255).astype(np.uint8); h=np.clip(x[...,[0,1,2]]/np.percentile(x[...,[0,1,2]],99.3,axis=(0,1))*255,0,255).astype(np.uint8); o=g.copy(); c,_=cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_NONE)
    a=np.hstack([cv2.resize(z,(400,400),interpolation=cv2.INTER_NEAREST) for z in (g,h)]); k=400/x.shape[1]
    for cc in c: cv2.polylines(a,[((cc.reshape(-1,2)+.5)*k).astype(int)],True,(0,255,0),1)
    cv2.rectangle(a,(0,0),(520,20),(255,255,255),-1); cv2.putText(a,f"{nm} {t}: left colour, right NIR/R/G",(4,15),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1,cv2.LINE_AA); P.append(a)
t=pd.DataFrame(R); print(t.round(2).to_string(index=False))
while len(P)%3: P.append(np.full((400,800,3),255,np.uint8))
cv2.imwrite(S+"/search/look/ua25_compare.jpg",np.vstack([np.hstack(P[i:i+3]) for i in range(0,len(P),3)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,91])
