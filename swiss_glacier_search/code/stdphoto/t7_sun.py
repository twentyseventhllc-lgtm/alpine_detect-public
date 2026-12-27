"""t7_sun.py: can the direction of the sun be read from a picture? third moment of the brightness slope (a stone is followed by its shadow on the side away from the sun). Test on windows of glacier flights with known time"""
import sys; sys.path[:0]=["/data/glacier_work/search/stdphoto","/data/glacier_work/search/net/paint"]; import numpy as np,cv2,pandas as pd,paintnet as PN; D="/data/glacier_work/search/net/data/"
def moments(a,s=1.5,cl=None):
    """a = picture (R,G,B); 4 sums of the third moment of the slope of the log brightness, and the sum of |slope|^3"""
    g=np.log(a.astype(np.float32).mean(2)+12); g=cv2.GaussianBlur(g,(0,0),s); x=(g[1:-1,2:]-g[1:-1,:-2]); y=-(g[2:,1:-1]-g[:-2,1:-1]); m=np.hypot(x,y); v=(a[1:-1,1:-1].max(2)>12); c=np.quantile(m[v],.999) if v.any() else 1.; k=np.minimum(1,c/np.maximum(m,1e-6))*v; x=x*k; y=y*k; m=m*k; return np.array([(x**3).sum(),(x*x*y).sum(),(x*y*y).sum(),(y**3).sum(),(m**3).sum()])
TH=np.radians(np.arange(0,360,5)); 
def direction(M):
    """azimuth of the sun (from north, clockwise) and how clear it is (0..1)"""
    e,n=np.sin(TH),np.cos(TH); f=(M[0]*e**3+3*M[1]*e*e*n+3*M[2]*e*n*n+M[3]*n**3)/max(M[4],1e-9); i=int(np.argmax(f)); return float(np.degrees(TH[i])),float(f[i])
if __name__=="__main__":
    W=pd.read_csv(D+"windows.csv"); W=W[W.valid>.98]; W=W[W.res<.15].sample(700,random_state=2); R=[]
    for r in W.itertuples():
        a=cv2.imread(D+r.file)
        if a is None: continue
        a=a[...,::-1]; az,el=PN.sun(r.E,r.N,r.flight)
        for s in (1.5,3.):
            for sg in (1,): d,q=direction(moments(a,s)); R.append((s,az,el,d,q,(d-az+180)%360-180,float(np.median(a)),int(r.year)))
    R=pd.DataFrame(R,columns="s,az,el,d,q,err,med,year".split(","))
    for s,g in R.groupby("s"): print("blur",s,"median error",g.err.median().round(0),"share within 30 deg",(g.err.abs()<30).mean().round(2),"within 50",(g.err.abs()<50).mean().round(2),"opposite",(g.err.abs()>130).mean().round(2),"| clear ones (q above median): within 30",(g.err.abs()<30)[g.q>g.q.median()].mean().round(2),"| histogram",np.histogram(g.err,np.arange(-180,181,30))[0])
