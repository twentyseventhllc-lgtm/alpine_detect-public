"""zoom.py SHEET INDEX [SHEET INDEX ...]: closer look at tiles of the contact sheets, for example  zoom.py 12 7 12 20
Saves search/r46/zoom/SSS_II.jpg: colour 5 m | infrared 5 m (infrared shown as red: cloth, plastic, wood and plants glow red to yellow, ice and stone stay grey; for places without an infrared picture: the colour picture with colour strength doubled) | colour 30 m. North is up, the bar gives the scale, the corner marks in the 30 m picture show the 5 m picture.
Prints the size of the thing and its brightness against the ground around it (1 = like the ground). Works without network."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,numpy as np,cv2; cv2.setNumThreads(1); H=os.path.join(os.environ.get("R46_OUT","/data/glacier_work/search/r46/"),""); PX=520
def load(s,i):
    f=f"{H}zdata/{s:03d}_{i:02d}.npz"
    if not os.path.exists(f): return None
    z=np.load(f); p=lambda k: cv2.imdecode(z[k],cv2.IMREAD_UNCHANGED).astype(np.float32); return dict(a=p("a"),b=p("b"),w=p("w"),g=z["g"],gw=z["gw"],ir=bool(z["ir"]),info=z["info"])
def cut(y,g,size,px):
    r,dx,dy=g; s=px/size; M=np.float32([[r*s,0,(dx+size/2)*s],[0,r*s,(size/2-dy)*s]]); M[:,2]+=.5*r*s-.5; return np.clip(cv2.warpAffine(y,M,(px,px),flags=cv2.INTER_CUBIC),0,255).astype(np.uint8).copy()
def bar(a,m,size,north=True):
    px=a.shape[0]; n=int(round(m*px/size)); k=px>300; x,y=px-n-(14 if k else 6),px-(16 if k else 7); f=.45 if k else .34; cv2.rectangle(a,(x-(6 if k else 3),y-(20 if k else 13)),(px-(6 if k else 2),y+(9 if k else 5)),(0,0,0),-1); cv2.rectangle(a,(x,y),(x+n,y+(3 if k else 2)),(255,255,255),-1); cv2.putText(a,f"{m:g} m",(x+1,y-4),cv2.FONT_HERSHEY_SIMPLEX,f,(255,255,255),1,cv2.LINE_AA)
    if north and k: cv2.rectangle(a,(4,4),(26,40),(0,0,0),-1); cv2.arrowedLine(a,(15,36),(15,20),(255,255,255),1,cv2.LINE_AA,tipLength=.4); cv2.putText(a,"N",(10,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA)
    return a
def ticks(a,l):
    px=a.shape[0]; h=px//2
    for p,q in (((h,0),(h,l)),((h,px-l),(h,px)),((0,h),(l,h)),((px-l,h),(px,h))): cv2.line(a,p,q,(255,0,255),1)
    return a
def corners(a,size,inner=5.):
    px=a.shape[0]; k,w=px//2,int(px/size*inner/2); l=max(5,px//40)
    for sx in (-1,1):
        for sy in (-1,1): p=(k+sx*w,k+sy*w); cv2.line(a,p,(p[0]-sx*l,p[1]),(255,0,255),1); cv2.line(a,p,(p[0],p[1]-sy*l),(255,0,255),1)
    return a
def strip(z,px,far):
    """the three pictures side by side"""
    l=16 if px>300 else 8; A=[ticks(bar(cut(z["a"],z["g"],5,px),1,5),l),ticks(bar(cut(z["b"],z["g"],5,px),1,5),l),corners(bar(cut(z["w"],z["gw"],far,px),5,far),far)]; return np.hstack([cv2.copyMakeBorder(x,0,0,1,1,cv2.BORDER_CONSTANT,value=(0,0,0)) for x in A])
def text(v,ir):
    a,l,w,n,r,g,b,q,t=v; f=lambda x: f"{x:.2f}" if x==x and x<30 else "-"; s=f"area {a:.2f} m2, {l:.1f} x {w:.1f} m | brightness against the ground: "; s+=f"infrared {f(n)}, " if ir else "no infrared picture, "; s+=f"red {f(r)}, green {f(g)}, blue {f(b)}"; return s+(f" | infrared to visible {f(q)} times the ground (peak {f(t)})" if ir and q==q else "")
if __name__=="__main__":
    try: L=[int(x) for x in sys.argv[1:]]; L=list(zip(L[::2],L[1::2])); assert L and len(sys.argv)%2==1
    except Exception: sys.exit("use: zoom.py SHEET INDEX [SHEET INDEX ...], for example zoom.py 12 7 12 20")
    os.makedirs(H+"zoom",exist_ok=True)
    for s,i in L:
        z=load(s,i)
        if z is None: print(s,i,"no such tile"); continue
        t=strip(z,PX,30); h=np.full((24,t.shape[1],3),255,np.uint8)
        for j,q in enumerate((f"sheet {s:03d}  tile {i}   colour 5 m","infrared as red, 5 m" if z["ir"] else "colour strength doubled, 5 m (no infrared)","colour 30 m")): cv2.putText(h,q,(8+j*(PX+2),17),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1,cv2.LINE_AA)
        f=f"{H}zoom/{s:03d}_{i:02d}.jpg"; cv2.imwrite(f,np.vstack([h,t])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92]); print(f); print("  "+text(z["info"],z["ir"]))
