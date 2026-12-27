import os; os.environ.update(OMP_NUM_THREADS="1")
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np,cv2,fastread,pickle; from nirsweep3 import K
from PIL import Image,ImageDraw,ImageFont; ft=lambda s:ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",s)
e,n=2654881.6,1155026.8; R=[("kry-2025-09-18t11020000","rgb"),("kry-2025-09-18t11020000","nrgb"),("kry-2025-09-18t11100000","nrgb")]; D={}
for k,kind in R: D[(k,kind)]=fastread.read(K[k][kind],e-30,n-30,e+30,n+30,conns=4)
pickle.dump(D,open(S+"/search/own/blue2.pkl","wb"))
def pic(d,kind,size,mode,c=(e,n),px=600):
    x=d["img"].astype(np.float32); r=d["res"]; v=d["valid"]; x=x if kind=="nrgb" else np.dstack([x[...,0]*0,x]); g=np.median(x[v],0); g=np.maximum(g,1); y=x/g; y=y[...,[1,2,3]] if mode=="colour" else y[...,[0,1,2]]; q=px/size; M=np.float32([[r*q,0,(d["E0"]-(c[0]-size/2))*q],[0,r*q,((c[1]+size/2)-d["N1"])*q]]); return (np.clip((cv2.warpAffine(y,M,(px,px),flags=cv2.INTER_CUBIC)-.25)/1.7,0,1)**.8*255).astype(np.uint8)
W=Image.new("RGB",(5*610,2*640),(255,255,255)); dr=ImageDraw.Draw(W); i=0
for row,size in enumerate((40,8)):
    for j,(k,kind,mode) in enumerate(((R[0][0],"rgb","colour"),(R[1][0],"nrgb","colour"),(R[2][0],"nrgb","colour"),(R[1][0],"nrgb","ir"),(R[2][0],"nrgb","ir"))):
        im=Image.fromarray(pic(D[(k,kind)],kind,size,mode)); q=ImageDraw.Draw(im); a=300; b=26 if size==40 else 110; q.ellipse((a-b,a-b,a+b,a+b),outline=(255,0,255),width=2); W.paste(im,(j*610,row*640+36)); dr.text((j*610+4,row*640+6),f"{k[4:18]} {kind} {mode} {size} m",font=ft(20),fill=(0,0,0))
W.save(S+"/search/own/blue2.jpg",quality=90)
# exact shift of the ground between the two photos and values of the piece
def gray(d): x=d["img"].astype(np.float32); y=cv2.GaussianBlur(x[...,1]+x[...,2],(0,0),1.); return y
a,b=D[R[1]],D[R[2]]; print("res",a["res"],b["res"],"corner difference",a["E0"]-b["E0"],a["N1"]-b["N1"])
A,B=gray(a),gray(b); h=min(A.shape[0],B.shape[0]); w=min(A.shape[1],B.shape[1]); A,B=A[:h,:w],B[:h,:w]
for sz in (100,160,220):
    c=h//2; p=A[c-sz:c+sz,c-sz:c+sz]; m=40; q=B[c-sz-m:c+sz+m,c-sz-m:c+sz+m]; r=cv2.matchTemplate(q,p,cv2.TM_CCOEFF_NORMED) if q.shape[0]>p.shape[0] else None
    if r is not None: _,mx,_,loc=cv2.minMaxLoc(r); print("ground around, window ±%d px: shift of photo 11:10 against 11:02 = %d, %d pixels, likeness %.2f"%(sz,loc[0]-m,loc[1]-m,mx))
for kk in (R[1],R[2]):
    d=D[kk]; x=d["img"].astype(np.float32); g=np.median(x.reshape(-1,4),0); y=x/g; bl=y[...,3]/np.maximum((y[...,1]+y[...,2])/2,.05); c=x.shape[0]//2; o=bl[c-60:c+60,c-60:c+60]; i=np.unravel_index(np.argmax(cv2.GaussianBlur(o,(0,0),.8)),o.shape); py,px_=c-60+i[0],c-60+i[1]; print(kk,"bluest place E %.1f N %.1f"%(d["E0"]+(px_+.5)*d["res"],d["N1"]-(py+.5)*d["res"]),"blue ratio %.2f"%bl[py,px_],"values/ground NIR,R,G,B",np.round(y[py-1:py+2,px_-1:px_+2].mean((0,1)),2))
