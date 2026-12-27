"""quick.py SERIAL[,..]|DRIFT WORKERS: light search for strongly red (and otherwise strongly coloured) spots around the landing places of known sondes, on the photos of the next 14 months"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,time,json,math; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/search/sonde"]; sys.dont_write_bytecode=True
import cv2; cv2.setNumThreads(1); import numpy as np,pandas as pd,fastread; from concurrent.futures import ProcessPoolExecutor
K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}
def spots1(f,E0,N0,E1,N1,top=6):
    d=fastread.read(K[f]["rgb"],E0,N0,E1,N1,conns=4); v=d["valid"]; r=d["res"]
    if v.mean()<.02: return [],0.
    a=cv2.GaussianBlur(d["img"][...,:3].astype(np.float32),(0,0),.7*.1/r if r<.2 else .5); k=max(3,int(4/r)|1); s=cv2.resize(a,None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA); bg=cv2.resize(cv2.blur(s,(9,9)),(a.shape[1],a.shape[0])); q=a/np.maximum(bg,8)*bg.mean(2,keepdims=True)          # colour cast of the ground around taken out
    red=q[...,0]-np.maximum(q[...,1],q[...,2]); chroma=q.max(2)-q.min(2); out=[]
    for name,x,lo in (("red",red,26.),("any",chroma,55.)):
        m=((x>lo)&v).astype(np.uint8); n,lb,st,ce=cv2.connectedComponentsWithStats(m,8); L=[]
        for i in range(1,n):
            ar=st[i,4]*r*r
            if ar<.03 or ar>6: continue
            y0,y1,x0,x1=st[i,1],st[i,1]+st[i,3],st[i,0],st[i,0]+st[i,2]; mm=lb[y0:y1,x0:x1]==i; w=x[y0:y1,x0:x1][mm]; c=a[y0:y1,x0:x1][mm]; b=bg[int(ce[i][1]),int(ce[i][0])]; L.append(dict(kind=name,flight=f[4:18],E=round(d["E0"]+(ce[i][0]+.5)*r,2),N=round(d["N1"]-(ce[i][1]+.5)*r,2),area=round(ar,2),peak=round(float(w.max()),1),mass=round(float(w.sum()*r*r),2),R=round(float(c[:,0].mean()/b[0]),2),G=round(float(c[:,1].mean()/b[1]),2),B=round(float(c[:,2].mean()/b[2]),2)))
        out+=sorted(L,key=lambda z:-z["peak"])[:top]
    return out,float(v.mean()*(E1-E0)*(N1-N0)/1e6)
def spots(f,E0,N0,E1,N1,top=6):
    out=[]; km=0.
    for e in np.arange(E0,E1,150.):
        for n in np.arange(N0,N1,150.): L,k=spots1(f,e,n,min(e+150,E1),min(n+150,N1)); out+=L; km+=k
    return [z for name in ("red","any") for z in sorted([z for z in out if z["kind"]==name],key=lambda z:-z["peak"])[:top]],km
def job(a):
    s,f,box=a
    for t in range(3):
        try: L,k=spots(f,*box); return s,f,L,k
        except Exception as x: err=str(x)[:100]; time.sleep(1)
    return s,f,err,0.
if __name__=="__main__":
    O=pd.read_csv(S+"/search/sonde/onice.csv"); O=O[O.later.notna()]; O=O[O.serial.isin(sys.argv[1].split(","))] if not sys.argv[1].replace(".","").isdigit() else O[(O.drift<float(sys.argv[1]))&(O.drift>=float(sys.argv[3]) if len(sys.argv)>3 else True)]; J=[]
    for r in O.itertuples():
        F=[k for k in K if any(k[4:18]==x for x in r.later.split()) and K[k]["rgb"]]; F=[f for f in F if (pd.Timestamp(f[4:14])-pd.Timestamp(r.landed)).days<430]; H=max(150,r.drift*.6+130); cx,cy=(r.E+r.gE)/2,(r.N+r.gN)/2; J+=[(r.serial,f,(cx-H,cy-H,cx+H,cy+H)) for f in F]
    t=time.time(); A=[]; print(len(O),"sondes",len(J),"pictures",flush=True)
    with ProcessPoolExecutor(int(sys.argv[2])) as p:
        for s,f,L,k in p.map(job,J):
            o=O[O.serial==s].iloc[0]
            if isinstance(L,str): print(s,f,"ERR",L); continue
            print(f"{s} landed {o.landed} {'ozone' if o.ozone else ''} last {o.E}/{o.N} at {o.alt} m, ground {o.gE}/{o.gN}; photo {f[4:18]} {k:.3f} km2",flush=True)
            for z in L: z.update(serial=s,d_last=round(math.hypot(z["E"]-o.E,z["N"]-o.N)),d_ground=round(math.hypot(z["E"]-o.gE,z["N"]-o.gN))); A.append(z)
            for z in [z for z in L if z["kind"]=="red"][:3]+[z for z in L if z["kind"]=="any"][:2]: print("    ",{k:z[k] for k in ("kind","E","N","area","peak","R","G","B","d_last","d_ground")},flush=True)
    pd.DataFrame(A).to_csv(sys.argv[4] if len(sys.argv)>4 else "quick.csv",index=False); print("done",round(time.time()-t),"s")
