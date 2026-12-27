"""draw.py: contact sheet tiles in the style of search/chips.py, but drawn from a window that is already in memory (real or painted, same code). One thing = colour 12 m | infrared composite 6 m."""
from meas import *
PX=180
def tone(c): return 255*(np.clip(c,0,420)/420)**.62
def cut(y,d,E,N,size,px,interp=cv2.INTER_CUBIC):
    r=d["res"]; s=px/size; M=np.float32([[r*s,0,(d["E0"]-(E-size/2))*s],[0,r*s,((N+size/2)-d["N1"])*s]]); M[:,2]+=.5*r*s-.5; return cv2.warpAffine(y,M,(px,px),flags=interp)
def balance(d,E,N,half=8.5):
    w=crop(d,E,N,half); g=w["img"][w["valid"]].astype(np.float32); return np.maximum(np.median(g,0),1.) if len(g) else np.ones(4,np.float32)
def tile(d,E,N,label,mark=True):
    b=balance(d,E,N); c=tone(d["img"].astype(np.float32)/b*105.); A=[cut(c[...,[1,2,3]],d,E,N,12,PX),cut(c[...,[0,1,2]],d,E,N,6,PX)]; A=[np.clip(a,0,255).astype(np.uint8).copy() for a in A]; h=PX//2
    if mark:
        for p,q in (((h,0),(h,14)),((h,PX-14),(h,PX)),((0,h),(14,h)),((PX-14,h),(PX,h))): cv2.line(A[0],p,q,(255,0,255),1)
    t=np.hstack(A); t[:,PX-1:PX+1]=0; cv2.rectangle(t,(0,0),(9*len(label)+6,16),(255,255,255),-1); cv2.putText(t,label,(3,13),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1,cv2.LINE_AA); return t
def sheet(T,out,cols=5,lines=8,q=90):
    T=[t if t is not None else np.full((PX,PX*2,3),255,np.uint8) for t in T]
    while len(T)<cols*lines and len(T)%cols: T.append(np.full((PX,PX*2,3),255,np.uint8))
    T=[cv2.copyMakeBorder(t,2,2,2,2,cv2.BORDER_CONSTANT,value=(0,0,0)) for t in T]; cv2.imwrite(out,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,q])
