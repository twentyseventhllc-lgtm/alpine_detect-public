import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pickle
D=pickle.load(open(S+"/search/own/fin_back.pkl","rb")); R=pickle.load(open(S+"/search/own/fin_path.pkl","rb")); rows=[]
for k,e,n in R:
    img,v,r,E0,N1=D[k]; x=img[...,:3].astype(np.float32); cx,cy=(e-E0)/r,(N1-n)/r; h=int(60/r); X,Y=int(cx),int(cy); w=x[Y-h:Y+h,X-h:X+h]; g=np.median(w.reshape(-1,3),0); y=cv2.GaussianBlur(w,(0,0),.8)/g; o=y[...,0]/np.maximum((y[...,1]+y[...,2])/2,.02)
    yy,xx=np.mgrid[0:2*h,0:2*h]; de=(xx-h)*r; dn=-(yy-h)*r; q=np.hypot(de,dn); sd=1.4826*np.median(np.abs(o[q<20]-np.median(o[q<20])))
    m=(o>max(1.12,np.median(o[q<20])+5*sd)); c,l,st,ce=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); L=[]
    for i in range(1,c):
        d=np.hypot((ce[i][0]-h)*r,(ce[i][1]-h)*r)
        if st[i,4]>=3 and d<12: z=l==i; L.append((round(d,1),round((ce[i][0]-h)*r,1),round(-(ce[i][1]-h)*r,1),round(st[i,4]*r*r,2),round(float(o[z].max()),2),*[round(float(np.median(y[...,b][z])),2) for b in range(3)]))
    print(k[4:14],"noise of the red share %.3f; reddish places within 12 m of the expected spot (dist, dE, dN, m2, strength, R,G,B):"%sd,sorted(L)[:8])
    def tile(size,px):
        kk=px/size; M=np.float32([[r*kk,0,(E0-(e-size/2))*kk],[0,r*kk,((n+size/2)-N1)*kk]]); a=cv2.warpAffine(img[...,:3],M,(px,px),flags=cv2.INTER_CUBIC).astype(np.float32); a=np.clip((a/g-.3)/1.4,0,1)**.8*255; return a.astype(np.uint8)
    a,b=tile(16,420),tile(6,420)
    for t,s in ((a,16),(b,6)):
        p=420/s; c0=210; cv2.circle(t,(c0,c0),int(1.0*p),(255,0,255),1); cv2.line(t,(10,410),(10+int((5 if s==16 else 1)*p),410),(255,255,0),3)
    cv2.putText(a,k[4:14]+" expected place, 16 m",(5,16),0,.48,(255,255,0),1,cv2.LINE_AA); cv2.putText(b,"6 m",(5,16),0,.48,(255,255,0),1,cv2.LINE_AA); rows.append(np.hstack([a,b]))
while len(rows)%2: rows.append(np.zeros_like(rows[0]))
cv2.imwrite(S+"/search/own/fin_years.jpg",np.vstack([np.hstack(rows[i:i+2]) for i in range(0,len(rows),2)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])
