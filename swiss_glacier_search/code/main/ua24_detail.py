"""The red object of 22 Aug 2024 on the Lauteraar arm in detail: enlarged, brightness, colour, and the holes around it for comparison"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2
from kry import items, read
E,N=2656000.1,1159405.1; f=[f for f in items(E-200,N-200,E+200,N+200) if f["id"].startswith("kry-2024-08-22t0856")][0]
H=30.; d=read(f["rgb"],E-H,N-H,E+H,N+H); I=d["img"][...,:3]; res=d["res"]; print(I.shape,res)
lab=cv2.cvtColor(I.astype(np.float32)/255,cv2.COLOR_RGB2LAB); L,A,B=lab[...,0],lab[...,1],lab[...,2]; bg=cv2.medianBlur(I,31); lb=cv2.cvtColor(bg.astype(np.float32)/255,cv2.COLOR_RGB2LAB)
px=lambda e,n:((e-d["E0"])/res-.5,(d["N1"]-n)/res-.5)
def crop(a,e,n,s,p=520,interp=cv2.INTER_CUBIC):
    x,y=px(e,n); k=s/res/2; x0,x1,y0,y1=[int(round(v)) for v in (x-k,x+k,y-k,y+k)]; return cv2.resize(a[y0:y1,x0:x1],(p,p),interpolation=interp)
def lab8(a,lo,hi,cm): return cv2.applyColorMap((np.clip((a-lo)/(hi-lo),0,1)*255).astype(np.uint8),cm)[...,::-1]
# dark holes in the same 60 m window: connected regions much darker than their surroundings
D=(L<lb[...,0]-16).astype(np.uint8); n,lm,st,ce=cv2.connectedComponentsWithStats(cv2.morphologyEx(D,cv2.MORPH_OPEN,np.ones((2,2),np.uint8)),8); R=[]
for i in range(1,n):
    if st[i,4]>=40: R.append((st[i,4]*res*res,d["E0"]+(ce[i][0]+.5)*res,d["N1"]-(ce[i][1]+.5)*res,float(L[lm==i].min()),i))
R.sort(reverse=True); print("dark shapes in 60 x 60 m:"); [print(f"   {a:.2f} m2 at {e:.1f}/{m:.1f}, darkest L {q:.0f}") for a,e,m,q,_ in R[:14]]
rows=[]
P=[("red object",E+.3,N+.3)]+[(f"hole {k+1}",e,m) for k,(a,e,m,q,_) in enumerate([r for r in R if np.hypot(r[1]-E,r[2]-N)>2.5][:4])]
def lbl(im,t): im=im.copy(); cv2.rectangle(im,(0,0),(12*len(t)+6,24),(255,255,255),-1); cv2.putText(im,t,(4,17),cv2.FONT_HERSHEY_SIMPLEX,.55,(0,0,0),1,cv2.LINE_AA); return im
for t,e,m in P:
    c=crop(I,e,m,5.,360); g=np.clip((c.astype(np.float32)-40)*1.5,0,255).astype(np.uint8); rows.append(np.vstack([lbl(c,f"{t} {e:.0f}/{m:.0f}"),lbl(crop(I,e,m,5.,360,cv2.INTER_NEAREST),"pixels"),lbl(crop(lab8(L,15,80,cv2.COLORMAP_BONE),e,m,5.,360),"brightness"),lbl(crop(lab8(A,-20,20,cv2.COLORMAP_TWILIGHT_SHIFTED),e,m,5.,360),"green (blue) - red"),lbl(crop(lab8(B,-20,20,cv2.COLORMAP_TWILIGHT_SHIFTED),e,m,5.,360),"blue - yellow")]))
cv2.imwrite(S+"/search/look/ua24_detail.jpg",np.hstack(rows)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,93])
x,y=[int(round(v)) for v in px(E,N)]
np.set_printoptions(linewidth=220); print("L\n",L[y-14:y+8,x-8:x+18].round(0).astype(int)); print("a\n",A[y-14:y+8,x-8:x+18].round(0).astype(int))
