"""find.py E N [Z] : all original single photos of 2026 (list col.csv) that show the place, with ground pixel size and position in the photo; geo.py-like collinearity"""
import sys,numpy as np,pandas as pd; S="/data/glacier_work"; sys.path.insert(0,S+"/search")
def rot(o,p,k):
    o,p,k=np.radians(o),np.radians(p),np.radians(k); co,so,cp,sp,ck,sk=np.cos(o),np.sin(o),np.cos(p),np.sin(p),np.cos(k),np.sin(k)
    return np.stack([np.stack([cp*ck,-cp*sk,sp],-1),np.stack([co*sk+so*sp*ck,co*ck-so*sp*sk,-so*cp],-1),np.stack([so*sk-co*sp*ck,so*ck+co*sp*sk,co*cp],-1)],-2)
def load(): return pd.read_csv(S+"/search/lubis/col.csv",sep=";",encoding="utf-8-sig")
def project(d,E,N,Z):
    R=rot(d.omega.values,d.phi.values,d.kappa.values); v=np.stack([E-d.easting.values,N-d.northing.values,Z-d.altitude.values],-1); q=np.einsum("nji,nj->ni",R,v); f=d.focal_length.values
    x=-f*q[:,0]/q[:,2]; y=-f*q[:,1]/q[:,2]; ps=d.pixel_size.values/1000; return x/ps+d.samples.values/2, d.lines.values/2-y/ps, -q[:,2]*ps/f
def covering(d,E,N,Z,edge=60):
    s,l,g=project(d,E,N,Z); m=(s>edge)&(s<d.samples-edge)&(l>edge)&(l<d.lines-edge)&(d.altitude>Z); r=d[m].copy(); r["s"],r["l"],r["gsd"]=s[m],l[m],g[m]; return r.sort_values("capture_time")
if __name__=="__main__":
    import place; E,N=float(sys.argv[1]),float(sys.argv[2]); Z=float(sys.argv[3]) if len(sys.argv)>3 else place.height(E,N); r=covering(load(),E,N,Z); print("height",Z,len(r),"photos"); print(r[["feature_id","capture_time","sensor_id","altitude","s","l","gsd"]].round(3).to_string(index=False))
