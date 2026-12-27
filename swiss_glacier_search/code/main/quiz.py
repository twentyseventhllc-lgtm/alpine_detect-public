"""quiz.py: numbered pictures without any hint for independent reviewers: the open finds, known things as controls, and two painted-in lying people (to see whether a body would be recognised at all).
Each picture: left 6 m wide, right 24 m wide, both from the photo's own pixels. The key is kept apart in quiz_key.json."""
import sys, json; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read
def body(img,res,cx,cy,angle,jacket,trousers,sun_az=150.,sun_el=45.,seed=0):
    """a person lying on the ground, painted at 2 cm, seen through the photo's sharpness; jacket, trousers: RGB as they look in this photo"""
    rng=np.random.default_rng(seed); k=5; h,w=img.shape[:2]; r=int(1.4/res); x0,y0=int(cx)-r,int(cy)-r; n=(2*r+1)*k; u=res/k; M=np.zeros((n,n),np.float32); C=np.zeros((n,n,3),np.float32); c=n/2; a=np.radians(angle); ax=np.array([np.cos(a),np.sin(a)]); px=np.array([-ax[1],ax[0]])
    def limb(p,q,wd,col):
        P=[tuple(int(round(v)) for v in (np.array([c,c])+(ax*s[0]+px*s[1])/u)) for s in (p,q)]; cv2.line(M,P[0],P[1],1.,max(1,int(wd/u)),cv2.LINE_AA); cv2.line(C,P[0],P[1],col,max(1,int(wd/u)),cv2.LINE_AA)
    limb((-.05,-.1),(-.48,-.17),.17,trousers); limb((-.48,-.17),(-.86,-.12),.13,trousers); limb((-.05,.1),(-.42,.27),.17,trousers); limb((-.42,.27),(-.78,.2),.13,trousers); limb((.0,0),(.48,0),.40,jacket); limb((.45,-.2),(.2,-.42),.12,jacket); limb((.2,-.42),(.05,-.3),.10,jacket); limb((.47,.2),(.75,.42),.12,jacket); limb((.72,0),(.74,0),.21,(95,75,62))
    d=.22/np.tan(np.radians(sun_el)); s=np.radians(sun_az+180); sh=cv2.warpAffine(M,np.float32([[1,0,np.sin(s)*d/u],[0,1,-np.cos(s)*d/u]]),(n,n)); sh=np.clip(sh-M,0,1); bl=.75*k
    f=lambda A: cv2.resize(cv2.GaussianBlur(A,(0,0),bl),(2*r+1,2*r+1),interpolation=cv2.INTER_AREA)
    m,s2,col=f(M)[...,None],f(sh)[...,None],f(C); out=img.astype(np.float32).copy(); w0=out[y0:y0+2*r+1,x0:x0+2*r+1]; tex=w0-cv2.GaussianBlur(w0,(0,0),2); w1=w0*(1-.62*s2); w1=w1*(1-m)+col+tex*.35*m+rng.normal(0,2.5,w0.shape)*m; out[y0:y0+2*r+1,x0:x0+2*r+1]=w1; return out.clip(0,255).astype(np.uint8)
def shot(fid,E,N,paint=None,px=720):
    f=[f for f in items(E-300,N-300,E+300,N+300) if f["id"]==fid][0] if isinstance(fid,str) else None; P=[]
    if f is not None: d=read(f["rgb"],E-12.5,N-12.5,E+12.5,N+12.5); a,r,x0,y1=d["img"][...,:3],d["res"],d["E0"],d["N1"]
    else:
        from finder import read_window
        p=read_window(fid,E-12.5,N-12.5,E+12.5,N+12.5,res=.1); a,r,x0,y1=p.img,p.res,p.transform.c,p.transform.f
    if paint: a=body(a,r,(E-x0)/r-.5,(y1-N)/r-.5,**paint)
    for s in (6.,24.):
        n=int(round(s/r)); cx,cy=(E-x0)/r,(y1-N)/r; b=a[int(round(cy-n/2)):int(round(cy+n/2)),int(round(cx-n/2)):int(round(cx+n/2))]; b=cv2.resize(b,(px,px),interpolation=cv2.INTER_NEAREST if s<10 else cv2.INTER_CUBIC); L=1 if s<10 else 5; q=int(L/s*px); cv2.rectangle(b,(8,px-26),(24+q+44,px-6),(255,255,255),-1); cv2.line(b,(14,px-12),(14+q,px-12),(0,0,0),3); cv2.putText(b,f"{L} m",(20+q,px-10),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1,cv2.LINE_AA)
        if s>10:
            t=int(3/s*px)
            for dx,dy in ((1,0),(-1,0),(0,1),(0,-1)): cv2.line(b,(px//2+dx*t,px//2+dy*t),(px//2+dx*(t+26),px//2+dy*(t+26)),(255,0,255),2)
        P.append(b)
    return np.hstack([P[0],np.full((px,8,3),255,np.uint8),P[1]])
Z23,Z24,Z25="kry-2023-08-21t09070000","kry-2024-08-20t10560000","kry-2025-09-06t10400000"
L=[("Breithorn A 2023",Z23,2624993.2,1089847.5,None),("Breithorn B 2023",Z23,2624979.95,1089844.05,None),("Breithorn D 2024",Z24,2625033.45,1089879.6,None),("Breithorn E 2025",Z25,2625053.0,1089902.25,None),("Breithorn F 2025",Z25,2624977.0,1089825.4,None),
("Gries July 2022","kry-2022-07-13t10530000",2667163.7,1142547.3,None),("Gries Sept 2022","kry-2022-09-12t10280000",2667163.4,1142547.3,None),("Plaine Morte strip 2024","kry-2024-08-22t08130000",2603541.9,1136230.8,None),
("control hiker Gries 2022","kry-2022-09-12t10280000",2671401.1,1144946.4,None),("control hiker Gries 2023","kry-2023-08-20t08340000",2666784.6,1141886.7,None),("control hiker Plaine Morte 2023","kry-2023-08-20t09550000",2604145.6,1135651.8,None),
("control life buoy","kry-2022-07-13t10530000",2671490.1,1145948.2,None),("control rusty rock 2023",Z23,2624903.85,1090245.25,None),("control rusty rock 2025",Z25,2624914.1,1090061.5,None),("control deck chair","kry-2022-07-16t09180000",2603881.3,1135418.3,None),
("painted body, red jacket",Z24,2625021.0,1089826.0,dict(angle=25,jacket=(158,62,66),trousers=(52,56,66),sun_az=165,sun_el=50,seed=1)),("painted body, dull clothes","kry-2022-07-13t10530000",2667178.0,1142541.0,dict(angle=110,jacket=(92,80,70),trousers=(48,50,54),sun_az=165,sun_el=62,seed=2))]
if __name__=="__main__":
    extra=json.load(open(S+"/search/quiz_extra.json")) if len(sys.argv)>1 else []; L+= [tuple(e) for e in extra]; rng=np.random.default_rng(20261226); order=rng.permutation(len(L)); key={}
    for i,j in enumerate(order,1): nm,fid,E,N,p=L[j]; cv2.imwrite(f"{S}/search/review/item_{i:02d}.jpg",shot(fid,E,N,p)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,94]); key[i]=[nm,fid,E,N]
    json.dump(key,open(S+"/search/quiz_key.json","w"),indent=1); print(key)
