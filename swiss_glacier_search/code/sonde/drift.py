"""drift.py: where the weather sondes started at Payerne came down (winds of the analysis time, simple climb, burst and parachute descent, many tries with varied rates)."""
import sys,glob,os; sys.dont_write_bytecode=True; S="/data/glacier_work"; D=S+"/search/sonde"; sys.path.insert(0,D)
import numpy as np
from pyproj import Transformer
from gfs import LEV,LAT,LON
T=Transformer.from_crs(4326,2056,always_xy=True); P=np.array(LEV,float)
def zstd(p):                                                                    # height of a pressure level, standard atmosphere, m
    p=np.asarray(p,float); z=np.empty_like(p); a=p>=226.32; z[a]=44330.8*(1-(p[a]/1013.25)**.190263); b=(p<226.32)&(p>=54.75); z[b]=11000+6341.6*np.log(226.32/p[b]); c=(p<54.75)&(p>=8.68); z[c]=20000+216650*((54.75/p[c])**(1/34.1632)-1); d=p<8.68; z[d]=32000+228650/2.8*((8.68/p[d])**(2.8/34.1632)-1); return z
Z=zstd(P)
def rho(z): return 1.225*np.exp(-z/8300.)*np.where(z>11000,np.exp(-(z-11000)/40000.),1.)
def fly(W,n,rng,zend=2400.):
    """W: winds (2, level, lat, lon) -> landing points E, N (n tries)"""
    lat=np.full(n,46.813); lon=np.full(n,6.9437); z=np.full(n,491.); w=rng.normal(5.3,.5,n); top=np.clip(rng.normal(33000,3000,n),15000,37500); v0=np.clip(rng.normal(6.5,1.7,n),3.,12.); err=rng.normal(0,1.2,(2,n)); up=np.ones(n,bool); live=np.ones(n,bool); dt=30.; t=0
    while live.any() and t<5*3600:
        k=np.interp(z,Z,np.arange(len(Z))); k0=np.clip(k.astype(int),0,len(Z)-2); f=k-k0; i=np.clip(LAT[0]-lat,0,len(LAT)-1.001); j=np.clip(lon-LON[0],0,len(LON)-1.001); i0,j0=i.astype(int),j.astype(int); di,dj=i-i0,j-j0; uv=0
        for a,wa in ((0,1-f),(1,f)):
            for b,wb in ((0,1-di),(1,di)):
                for c,wc in ((0,1-dj),(1,dj)): uv=uv+W[:,k0+a,i0+b,j0+c]*wa*wb*wc
        uv=uv+err; lat=lat+live*uv[1]*dt/111200.; lon=lon+live*uv[0]*dt/(111320.*np.cos(np.radians(lat)))
        z=z+live*np.where(up,w,-v0*np.sqrt(1.225/rho(z)))*dt; up&=z<top; live&=up|(z>zend); t+=dt
    return T.transform(lon,lat)
if __name__=="__main__":
    F=sorted(glob.glob(D+"/cache/*.npz")); rng=np.random.default_rng(1); n=200; R=[]
    for f in F: E,N=fly(np.load(f)["W"],n,rng); R.append((os.path.basename(f)[:-4],E,N))
    ids=[r[0] for r in R]; E=np.array([r[1] for r in R]); N=np.array([r[2] for r in R]); np.savez(D+"/landings.npz",ids=ids,E=E,N=N); print(len(ids),"launches",ids[0],ids[-1]); med=np.median(E,1),np.median(N,1)
    print("median landing E of all",np.percentile(med[0],[5,25,50,75,95]).round(-3),"N",np.percentile(med[1],[5,25,50,75,95]).round(-3)); print("spread of the tries of one launch (km):",np.round(np.median(np.hypot(E-med[0][:,None],N-med[1][:,None]),1).mean()/1000,1))
    for name,e,nn in (("Lauteraar (red thing)",2656000,1159405),("Breithorn Zermatt",2625000,1089850),("Gries",2671000,1144500),("Trift",2670000,1168000),("Plaine Morte",2606000,1137000),("Aletsch Konkordia",2647000,1150500)):
        o=[name]
        for r in (5000,10000,15000): d=np.hypot(E-e,N-nn)<r; o.append(f"within {r//1000} km: {d.mean(1).sum():.1f} sondes, per km2 {d.mean(1).sum()/(np.pi*r*r/1e6):.4f}")
        print(" | ".join(o))
    d=(np.hypot(E-2656000,N-1159405)<6000).mean(1); print("launches most likely to have come down within 6 km of the red thing (analysis hour 12 = started about 11 UTC, 00 = started about 23 UTC the day before):")
    for i in np.argsort(-d)[:25]: print(ids[i],f"{d[i]:.2f}","median",round(med[0][i]),round(med[1][i]))
