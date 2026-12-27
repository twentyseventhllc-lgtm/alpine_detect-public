"""first.py : first-look pages of a part, 9 things a page (one row each): natural 4 m | strong colours 4 m (yellow arrow = shadow of a thing 1 m high) | natural 16 m | the same spot (5 m, strong colours) on up to 6 other photos, nearest in time first, ground matched; number = how well the ground fits (over .35 = same ground)
 also tests.csv: per thing the look of the spot on every other photo (there / gone / ground changed)"""
import sys; from lib import *; from lib import _w; Z=196; Q=real(); a,b=(int(x) for x in sys.argv[1:3]) if len(sys.argv)>2 else (0,len(Q)); PER=9
def sig(d,E,N):
    """how much the middle (1.2 m) stands out from the ring round it: colour difference (red, green, blue in logs), 3 x 3 cells mean kept as the look"""
    t=_w(d["img"][...,:3],d,E,N,3.2,32).astype(np.float32)+4; g=np.median(np.concatenate([t[:8].reshape(-1,3),t[-8:].reshape(-1,3),t[:,:8].reshape(-1,3),t[:,-8:].reshape(-1,3)]),0); return cv2.GaussianBlur(np.log(t/g),(0,0),1.)
def like(p,q):
    """likeness of the thing in two photos: p = own look, q = other; best of small shifts; 1 = the same"""
    c=p[8:24,8:24]; w=np.linalg.norm(c,axis=2); w=w*(w>=np.percentile(w,55)); best=-9
    for dy in range(-5,6):
        for dx in range(-5,6):
            r=q[8+dy:24+dy,8+dx:24+dx]; v=float((w[...,None]*c*r).sum()/max((w[...,None]*c*c).sum(),1e-6)); best=max(best,v)
    return best
R=[]
for pg in range(a//PER,(b+PER-1)//PER):
    rows=[]
    for q in Q.iloc[pg*PER:min((pg+1)*PER,b)].itertuples():
        O=photos(q.E,q.N,10.); own=next((d for _,s,d in O if s==q.flight),None)
        if own is None: own=win(q.flight,"rgb",q.E,q.N,10.)
        az,el=sun(q.E,q.N,q.flight); T=[ticks(bar(label(natural(own,q.E,q.N,4,Z),f"k{q.k} {q.flight[4:14]}"),4)),arrow(ticks(bar(label(strong(own,q.E,q.N,4,Z),"strong"),4)),4,az,el),bar(label(natural(own,q.E,q.N,16,Z),"16 m"),16,5)]; day=pd.Timestamp(q.flight[4:14]); me=sig(own,q.E,q.N); S_=[]
        for t,s,d in O:
            if s==q.flight: continue
            dE,dN,v=match(own,d,q.E,q.N); x=like(me,sig(d,q.E+dE,q.N+dN)); dt=(pd.Timestamp((t[:10] if s[:3]!="std" else t[:4]+"-08-15"))-day).days/365.25; w="SAME DAY " if t[:10]==q.flight[4:14] else ""; res="ground changed" if v<.3 else ("there" if x>.5 else "GONE" if x<.25 else "weak"); S_.append((abs(dt)+(.3 if s[:3]=="std" else 0)+(1.5 if d["res"]>.2 else 0),t,s,d,dE,dN,v)); R.append(dict(k=q.k,photo=t,source=s,pixel=round(d["res"],2),years=round(dt,1),ground=round(v,2),dE=round(dE,1),dN=round(dN,1),likeness=round(x,2),result=w+res))
        for _,t,s,d,dE,dN,v in sorted(S_,key=lambda z:z[0])[:6]:
            e,n=(q.E+dE,q.N+dN) if v>=.3 else (q.E,q.N); T.append(ticks(bar(label(strong(d,e,n,5,Z),f"{t[2:16]}  {v:.2f}",.36),5)))
        while len(T)<9: T.append(np.full((Z,Z,3),235,np.uint8))
        rows.append(np.hstack([frame(x) for x in T]))
    save(f"{C}z/first_{pg:02d}.jpg",np.vstack(rows),86); print("page",pg,len(rows),flush=True)
D=pd.DataFrame(R); f=C+"photos.csv"; D=pd.concat([pd.read_csv(f),D]).drop_duplicates(["k","source"],keep="last") if os.path.exists(f) and (a>0 or b<len(Q)) else D; D.to_csv(f,index=False); print("written",f,len(D))
