import sys; sys.path.insert(0,"."); from see import *
E,N=2672879.95,1159541.07; P=[]
for d in ("2021-08-20t102","2022-07-16t100","2023-08-20t092","2024-08-23t091"):
    try: P.append(crop(d,E,N,60,460,d))
    except Exception as x: print(d,x)
cv2.imwrite("pic/rhone_years.jpg",np.hstack(P)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
# is there a small white dot (the sonde itself) near the red thing in 2022? list the strongest compact white dots within 70 m
f=[k for k in K if k.startswith("kry-2022-07-16t100") and K[k]["rgb"]]; 
for i in f:
    d=fastread.read(K[i]["rgb"],E-75,N-75,E+75,N+75,conns=4)
    if d["valid"].mean()<.3: continue
    a=d["img"][...,:3].astype(np.float32); y=cv2.GaussianBlur(a.min(2),(0,0),.5); o=y-cv2.morphologyEx(y,cv2.MORPH_OPEN,cv2.getStructuringElement(cv2.MORPH_ELLIPSE,(9,9))); m=(o==cv2.dilate(o,np.ones((9,9))))&(o>25); Y,X=np.nonzero(m); r=d["res"]; L=sorted([(float(o[v,u]),round(d["E0"]+(u+.5)*r-E,1),round(d["N1"]-(v+.5)*r-N,1),a[v,u].astype(int).tolist()) for v,u in zip(Y,X)],reverse=True); print(i,"strongest white dots (strength, m east, m north of the red thing, colour):",L[:8],"count",len(L))
