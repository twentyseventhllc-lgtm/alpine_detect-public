import sys,math; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/people",S+"/search"]; sys.dont_write_bytecode=True
from lib import *; f="kry-2024-08-22t08130000"; E,N=2608929.8,1138910.6; az,el=sun(E,N,f); print("sun direction",round(az),"height",round(el,1)); d=fastread.read(K[f]["rgb"],E-8,N-8,E+8,N+8,conns=6); r=d["res"]; x=d["img"].astype(np.float32); V=x[...,:2].mean(2); med=np.median(V); a=math.radians(az+180); ux,uy=math.sin(a),math.cos(a)
for w in (-.2,-.1,0,.1,.2):
    P=[]; 
    for s in np.arange(-.6,4.2,.2):
        e,n=E+s*ux+w*uy,N+s*uy-w*ux; c=int((e-d["E0"])/r); q=int((d["N1"]-n)/r); P.append(V[q,c]/med)
    print("side",w,"brightness along the shadow, every 20 cm from -0.6 m:",np.round(P,2).tolist())
for h in (.5,1.,1.7): print("shadow of a thing",h,"m high:",round(h/math.tan(math.radians(el)),2),"m")
