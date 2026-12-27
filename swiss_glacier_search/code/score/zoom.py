"""zoom.py SHEET INDEX: closer look at one tile of a contact sheet, for example  zoom.py 12 7
Saves search/score/zoom/SHEET_INDEX.jpg: colour 5 m | infrared composite 5 m (infrared shown as red: cloth, plastic, wood and plants glow red to yellow, ice and stone stay grey) | colour 30 m; north is up.
Prints the size of the thing and its brightness against the ground around it (1 = like the ground)."""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,numpy as np,cv2; cv2.setNumThreads(1); H="/data/glacier_work/search/score/"; PX=560
def tone(c): return 255*(np.clip(c,0,420)/420)**.62
def cut(y,r,dx,dy,size):
    s=PX/size; M=np.float32([[r*s,0,(dx+size/2)*s],[0,r*s,(size/2-dy)*s]]); M[:,2]+=.5*r*s-.5; return np.clip(cv2.warpAffine(y,M,(PX,PX),flags=cv2.INTER_CUBIC),0,255).astype(np.uint8).copy()
def bar(a,m,size):
    n=int(round(m*PX/size)); x,y=PX-n-14,PX-16; cv2.rectangle(a,(x-6,y-20),(PX-6,y+9),(0,0,0),-1); cv2.rectangle(a,(x,y),(x+n,y+3),(255,255,255),-1); cv2.putText(a,f"{m:g} m",(x+2,y-5),cv2.FONT_HERSHEY_SIMPLEX,.45,(255,255,255),1,cv2.LINE_AA)
    cv2.rectangle(a,(4,4),(26,40),(0,0,0),-1); cv2.arrowedLine(a,(15,36),(15,20),(255,255,255),1,cv2.LINE_AA,tipLength=.4); cv2.putText(a,"N",(10,16),cv2.FONT_HERSHEY_SIMPLEX,.4,(255,255,255),1,cv2.LINE_AA); return a
def ticks(a,l=16):
    h=PX//2
    for p,q in (((h,0),(h,l)),((h,PX-l),(h,PX)),((0,h),(l,h)),((PX-l,h),(PX,h))): cv2.line(a,p,q,(255,0,255),1)
    return a
def picture(s,i):
    z=np.load(f"{H}zdata/{s:03d}_{i:02d}.npz"); a=z["a"].astype(np.float32)/z["med"]*105.; b=z["b"].astype(np.float32)/z["medw"]*105.; r,dx,dy=z["ga"]; R,DX,DY=z["gb"]; a,b=tone(a),tone(b)
    A=[ticks(bar(cut(a[...,[1,2,3]],r,dx,dy,5),1,5)),ticks(bar(cut(a[...,[0,1,2]],r,dx,dy,5),1,5)),bar(cut(b[...,[1,2,3]],R,DX,DY,30),5,30)]; k,w=PX//2,int(PX/30*2.5); 
    for sx in (-1,1):
        for sy in (-1,1): p=(k+sx*w,k+sy*w); cv2.line(A[2],p,(p[0]-sx*14,p[1]),(255,0,255),1); cv2.line(A[2],p,(p[0],p[1]-sy*14),(255,0,255),1)
    t=np.hstack([cv2.copyMakeBorder(x,0,0,2,2,cv2.BORDER_CONSTANT,value=(0,0,0)) for x in A]); h=np.full((24,t.shape[1],3),255,np.uint8)
    for j,q in enumerate((f"sheet {s:03d}  tile {i}   colour 5 m","infrared as red, 5 m","colour 30 m")): cv2.putText(h,q,(8+j*(PX+4),17),cv2.FONT_HERSHEY_SIMPLEX,.5,(0,0,0),1,cv2.LINE_AA)
    return np.vstack([h,t]),z["info"]
if __name__=="__main__":
    try: s,i=int(sys.argv[1]),int(sys.argv[2])
    except Exception: sys.exit("use: zoom.py SHEET INDEX, for example zoom.py 12 7")
    if not os.path.exists(f"{H}zdata/{s:03d}_{i:02d}.npz"): sys.exit("no such tile")
    os.makedirs(H+"zoom",exist_ok=True); t,v=picture(s,i); f=f"{H}zoom/{s:03d}_{i:02d}.jpg"; cv2.imwrite(f,t[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,92])
    print(f); print(f"spots {int(v[0])}, area of the infrared patch {v[1]:.2f} m2 (largest spot {v[2]:.2f} m2, {v[3]:.1f} x {v[4]:.1f} m)"); g=lambda x: f"{x:.2f}" if x<30 else "not measurable (edge of the picture)"; print(f"brightness against the ground around it: infrared {g(v[5])}, red {g(v[6])}, green {g(v[7])}, blue {g(v[8])}; infrared to visible {g(v[9])} times the ground (peak {g(v[10])})")
