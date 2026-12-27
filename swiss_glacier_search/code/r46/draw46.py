"""draw46.py: tiles of the contact sheets from a window in memory (real or painted, all file types, same code). One thing = colour 12 m | colour 5 m | infrared composite 5 m (infrared shown as red); without an infrared file the third picture is the colour picture 5 m with colour strength doubled."""
from meas46 import *
PX=180
def tone(c): return 255*(np.clip(c,0,420)/420)**.62
def cut(y,r,E0,N1,E,N,size,px): s=px/size; M=np.float32([[r*s,0,(E0-(E-size/2))*s],[0,r*s,((N+size/2)-N1)*s]]); M[:,2]+=.5*r*s-.5; return np.clip(cv2.warpAffine(y.astype(np.float32),M,(px,px),flags=cv2.INTER_CUBIC),0,255).astype(np.uint8).copy()
def strong(c): c=c.astype(np.float32); g=c.mean(2,keepdims=True); return np.clip(g+2*(c-g),0,255)
def looks(d,E,N,half=8.5):
    """-> colour picture and third picture (0..255, tone set by the middle brightness of 17 x 17 m)"""
    w=crop(d,E,N,half); v=w["valid"]; x=rgb01(d); m=np.maximum(np.median(rgb01(w)[v],0),.004) if v.any() else np.ones(3); c=tone(x/m*105.)
    if d["bands"]=="NRGB": y=d["img"][...,:3].astype(np.float32); m=np.maximum(np.median(w["img"][...,:3][v].astype(np.float32),0),1.) if v.any() else np.ones(3); return c,tone(y/m*105.)
    return c,strong(c)
def ticks(a,l=14,mid=True):
    h=a.shape[0]//2; n=a.shape[0]
    for p,q in (((h,0),(h,l)),((h,n-l),(h,n)),((0,h),(l,h)),((n-l,h),(n,h))): cv2.line(a,p,q,(255,0,255),1)
    return a
def tile(d,E,N,label):
    c,q=looks(d,E,N); r,E0,N1=d["res"],d["E0"],d["N1"]; A=[ticks(cut(c,r,E0,N1,E,N,12,PX)),cut(c,r,E0,N1,E,N,5,PX),cut(q,r,E0,N1,E,N,5,PX)]; t=np.hstack(A); t[:,PX-1:PX+1]=0; t[:,2*PX-1:2*PX+1]=0
    if label!="": cv2.rectangle(t,(0,0),(9*len(label)+6,16),(255,255,255),-1); cv2.putText(t,label,(3,13),cv2.FONT_HERSHEY_SIMPLEX,.45,(0,0,0),1,cv2.LINE_AA)
    return t
def sheet(T,out,cols=3,lines=9,q=90):
    b=np.full((PX,PX*3,3),255,np.uint8); T=[t if t is not None else b for t in T]
    while len(T)%cols: T.append(b)
    T=[cv2.copyMakeBorder(t,2,2,2,2,cv2.BORDER_CONSTANT,value=(0,0,0)) for t in T]; cv2.imwrite(out,np.vstack([np.hstack(T[i:i+cols]) for i in range(0,len(T),cols)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,q])
