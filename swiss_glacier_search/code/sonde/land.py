"""land.py SERIAL TOPZ GROUND E N: where the sonde must have touched down, from its own winds in the last part of the fall"""
import sys,math; sys.dont_write_bytecode=True; sys.path.insert(0,"."); import numpy as np
from track import track,T
s,top,g,e0,n0=sys.argv[1],*map(float,sys.argv[2:6]); d={}
for q in track(s):
    if q.get("lat") is not None: d.setdefault(q["datetime"][:19],q)
import datetime as dt
K=sorted(d); b=max(K,key=lambda k:d[k]["alt"]); P=[(dt.datetime.fromisoformat(k).timestamp(),*T.transform(d[k]["lon"],d[k]["lat"]),d[k]["alt"]) for k in K if k>b and d[k]["alt"]<top]; P=np.array(P); print(len(P),"positions below",top,"m; last at",P[-1,1:].round())
z=P[:,3]; B=np.arange(z.min(),top,100.); R=[]
for a in B:                                                                   # mean motion within layers of 100 m
    m=(z>=a)&(z<a+100)
    if m.sum()>3 and P[m,0].max()-P[m,0].min()>8: q=P[m]; dt_=q[-1,0]-q[0,0]; R.append(((q[0,3]+q[-1,3])/2,(q[-1,1]-q[0,1])/dt_,(q[-1,2]-q[0,2])/dt_,(q[-1,3]-q[0,3])/dt_))
R=np.array(R); print("layer height, drift east, drift north, sink rate (m/s)"); print(R[:14].round(1).tolist())
w=np.median(R[:5,3]); rng=np.random.default_rng(0); out={}
def fall(kind,u0,v0,zz,zero=None):
    E,N=P[-1,1],P[-1,2]; h=P[-1,3]
    while h>g:
        f=dict(same=1.,none=0.,ground=(h-g)/(P[-1,3]-g),ridge=max(0.,(h-zero)/(P[-1,3]-zero)) if zero else 0.)[kind]; E+=u0*f; N+=v0*f; h+=w
    return E,N
u,v=R[:3,1].mean(),R[:3,2].mean(); sp=np.hypot(R[:,1],R[:,2]); k=np.polyfit(R[:9,0],sp[:9],1); zero=-k[1]/k[0]; print("mean drift of the last 300 m:",round(u,1),round(v,1),"sink",round(w,1),"m/s; wind falls by",round(k[0]*100,2),"m/s per 100 m, reaches zero at",round(zero),"m")
for kind in ("same","ground","ridge","none"): E,N=fall(kind,u,v,None,zero if zero<P[-1,3] else None); print({"same":"wind stays the same down to the ice","ground":"wind fades evenly down to the ice","ridge":"wind goes on fading as in the part measured","none":"no more wind"}[kind],"->",round(E),round(N),"distance to the red thing",round(math.hypot(E-e0,N-n0)),"m")
