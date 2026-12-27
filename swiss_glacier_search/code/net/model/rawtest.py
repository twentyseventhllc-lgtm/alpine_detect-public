"""rawtest.py: false things on the RAW pictures of the test cells (stored cells of cells/ have halved colour resolution and give too few).
 rawtest.py collect SECONDS [n=480] [conns=3] [part= parts=] : reads the test cells from the servers exactly as the search does, first look with w/final.pt, keeps the raw crops (9.6 m) of all its places -> rawtest/PART_NNN.npz (can be started again)
 rawtest.py score NAME : second look of w/NAME.pt on these crops -> out/m_NAME_cells0.csv and .km.csv, the same tables as measure.py writes (then: measure.py NAME table, mklimits.py NAME)"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,glob,time; ME=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,ME); import numpy as np; D=ME+"/rawtest"
def collect(lim,opt):
    import netsweep as W,pandas as pd,json; from look2 import open_net,peaks; from measure import testcells; from runcells import on,maskkm; os.makedirs(D,exist_ok=True); W.start(f"{ME}/w/final.pt",int(opt.get("conns",3))); F=W.NET; p,w=int(opt.get("part",0)),int(opt.get("parts",1)); X=testcells(int(opt.get("n",480))); X=X.iloc[p::w]; have=set(); k=0
    for f in glob.glob(D+"/*.npz"): have|={tuple(c[:3].astype(int)) for c in np.load(f)["cells"]}; k+=os.path.basename(f).startswith(f"p{p}_")
    t0=time.time(); C=[]; R=[]; Q=[]; L=[]; n=0
    def save():
        nonlocal C,R,Q,L,k
        if C: np.savez_compressed(f"{D}/p{p}_{k:03d}.npz",cells=np.array(C,float),places=np.array(R,float).reshape(-1,7),rgb=np.array(Q,np.uint8).reshape(-1,96,96,3),lev=np.array(L,np.float16).reshape(-1,24,24)); k+=1; C,R,Q,L=[],[],[],[]
    for r in X.itertuples():
        if (int(r.year),int(r.E),int(r.N)) in have: continue
        if time.time()-t0>lim: break
        try: a,v=W.strip(r.flight,[r.E],r.N,int(opt.get("conns",3)))
        except Exception as x: print("ERR",r.year,r.E,r.N,repr(x)[:80],flush=True); continue
        n+=1; C.append((r.year,r.E,r.N,maskkm(r.E,r.N,v)))
        if v.mean()>=.001:
            P=peaks(F.heat(a,v),F.lim1,most=400); cr=F.crowded(P,P,v)
            for q,c in zip(P[:120],cr):
                E,N=r.E-6+q[1]*.1,r.N+206-q[0]*.1
                if 60<=q[0]<2060 and 60<=q[1]<2060 and on(E,N): i,j=int(q[0])//4*4,int(q[1])//4*4; R.append((r.year,r.E,r.N,q[0],q[1],q[2],c)); Q.append(a[i-48:i+48,j-48:j+48]); L.append(F.X[3,i-48:i+48,j-48:j+48].reshape(24,4,24,4).mean((1,3)))
        if len(C)>=30: save(); print(n,"cells",round(time.time()-t0),"s",flush=True)
    save(); print("END",n,"cells",round(time.time()-t0),"s",flush=True)
def crops(z):
    """prepared input (4 bands) of the stored raw crops"""
    import torch; x=torch.from_numpy(z["rgb"].astype(np.float32)).permute(0,3,1,2); l=torch.nn.functional.interpolate(torch.from_numpy(z["lev"].astype(np.float32))[:,None],scale_factor=4,mode="bilinear",align_corners=False); M=l/1.5+4.6; return torch.cat([(torch.log(x+6.)-M)*1.25,l],1).numpy()
def score(name):
    from look2 import open_net; import pandas as pd; F=open_net(f"{ME}/w/{name}.pt"); A=[]; C=[]; t0=time.time()
    for f in sorted(glob.glob(D+"/*.npz")):
        z=np.load(f); C.append(z["cells"]); p=z["places"]
        if not len(p): continue
        Y=crops(z); s=np.concatenate([F.score(Y[i:i+32],(0,5)) for i in range(0,len(Y),32)]); o=np.flatnonzero(s>=F.lim2); q=s.copy()
        if len(o): q[o]=(s[o]*2+6*np.concatenate([F.score(Y[o[i:i+32]],(1,2,3,4,6,7)) for i in range(0,len(o),32)]))/8
        A.append(np.column_stack([p,q-F.crowd[0]*np.log1p(np.maximum(p[:,6]-F.crowd[1],0))]))
    A,C=np.concatenate(A),np.concatenate(C); pd.DataFrame(dict(year=A[:,0].astype(int),cE=A[:,1].astype(int),cN=A[:,2].astype(int),row=A[:,3].round(),col=A[:,4].round(),E=(A[:,1]-6+A[:,4]*.1).round(1),N=(A[:,2]+206-A[:,3]*.1).round(1),z=A[:,7].round(3),z1=A[:,5].round(3),on=1)).to_csv(f"{ME}/out/m_{name}_cells0.csv",index=False); pd.DataFrame(dict(year=C[:,0].astype(int),cE=C[:,1].astype(int),cN=C[:,2].astype(int),flight="",km2=C[:,3].round(5))).to_csv(f"{ME}/out/m_{name}_cells0.km.csv",index=False)
    for f in glob.glob(f"{ME}/out/m_{name}_cells[1-9]*.csv"): os.remove(f)
    print(name,len(C),"raw cells",round(C[:,3].sum(),2),"km2",len(A),"places",round(time.time()-t0),"s")
if __name__=="__main__":
    opt=dict(a.split("=",1) for a in sys.argv[3:] if "=" in a); collect(float(sys.argv[2]),opt) if sys.argv[1]=="collect" else score(sys.argv[2])
