"""rows.py OUT.jpg SIZE_M PX MAXCOL "E,N[,name]" ...: many places in one picture; each place one band: natural above, strong colours below, one column per photo (oldest left); photo of the find marked if name = its day"""
import sys; from lib import *
out,z,Z,mc=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]),int(sys.argv[4]); B=[]
def lab(im,t,c=(0,0,0),bg=(255,255,255)):
    im=im.copy(); (w,h),_=cv2.getTextSize(t,0,.36,1); im[:h+5,:w+4]=bg; cv2.putText(im,t,(2,h+2),0,.36,c,1,cv2.LINE_AA); return im
for a in sys.argv[5:]:
    p=a.split(","); E,N=float(p[0]),float(p[1]); nm=p[2] if len(p)>2 else ""; P=photos(E,N,max(10.,z/2+2)); A=[]
    if len(P)>mc:   # keep the find's day and drop the coarsest / oldest
        keep=sorted(range(len(P)),key=lambda i:(P[i][0][:10]!=nm[:10] if nm else True, P[i][2]["res"]>.15, -int(P[i][0][:4])))[:mc]; P=[P[i] for i in sorted(keep)]
    for t,s,d in P:
        n=natural(d,E,N,z,Z); g=strong(d,E,N,z,Z); f=nm and t[:10]==nm[:10]
        for im in (n,g): cv2.line(im,(Z//2,0),(Z//2,5),(255,0,255),1); cv2.line(im,(0,Z//2),(5,Z//2),(255,0,255),1)
        cv2.line(g,(Z-6-int(Z/z),Z-6),(Z-6,Z-6),(255,0,255),2); A.append(np.vstack([lab(n,t.replace("countrywide","cw")+(f" .{int(round(d['res']*100))}" if d["res"]>.11 else ""),(255,255,255) if f else (0,0,0),(200,0,0) if f else (255,255,255)),g]))
    while len(A)<mc: A.append(np.full((2*Z,Z,3),255,np.uint8))
    h=np.hstack([np.pad(x,((0,0),(0,2),(0,0))) for x in A[:mc]]); b=np.full((18,h.shape[1],3),225,np.uint8); cv2.putText(b,f"{E:.1f}/{N:.1f}  {nm}  ({' '.join(p[3:])}) {z:.0f} m",(4,13),0,.42,(0,0,0),1,cv2.LINE_AA); B+= [b,h]; print(a,len(P),flush=True)
cv2.imwrite(out,np.vstack(B)[...,::-1],[1,88]); print(out)
