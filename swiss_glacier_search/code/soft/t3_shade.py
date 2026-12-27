"""t3_shade.py PART NPARTS SECONDS: shaded windows only: smoothing x noise factor; per patch the values needed for later cuts"""
import sys,time; S="/data/glacier_work"; sys.path[:0]=[S+"/search/soft",S+"/search",S+"/search/score/paint"]; sys.dont_write_bytecode=True
from softscan import *; from load_painted import get
P=pd.read_csv(S+"/search/score/paint/painted.csv"); P=P[~P.surface.isin(["water","unclear"])&(P.light=="shade")]; I=np.random.default_rng(5).permutation(sorted(P.id.unique())); part,np_,lim=int(sys.argv[1]),int(sys.argv[2]),float(sys.argv[3]); t0=time.time(); A=[]; done=[]
def noise(c,v):
    """scatter of the contrast around 1, median of |c-1| over about 5 m"""
    a=np.where(v,np.abs(c-1),0).astype(np.float32); s=cv2.resize(a,None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA); m=cv2.medianBlur(cv2.medianBlur(s,5),5); return np.maximum(cv2.resize(m,(c.shape[1],c.shape[0]),interpolation=cv2.INTER_LINEAR)*1.2533,.01)
for i in I[part::np_]:
    if time.time()-t0>lim: break
    done.append(i)
    for v in (-1,0,1,2,3):
        d=get(i,max(v,0)); img=d["orig"] if v<0 else d["img"]; E,N,r=d["E"],d["N"],d["res"]
        foot=cv2.dilate((d["cov"]>.2).astype(np.uint8),np.ones((5,5),np.uint8))>0
        for sm in (1.5,2.,2.5,3.):
            x,vis,bg,c=fields(img,d["valid"],r,sm); sd=noise(c,d["valid"]); z=(c-1)/sd
            for kz in (4.,5.,6.):
                b=(z>kz)&(c>1.25)&d["valid"]; n,lb,st,ce=cv2.connectedComponentsWithStats(b.astype(np.uint8),8)
                for q in range(1,n):
                    ar=st[q,4]*r*r
                    if ar<.05 or ar>6: continue
                    X,Y=ce[q]; e,nn=d["E0"]+(X+.5)*r,d["N1"]-(Y+.5)*r
                    if abs(e-E)>7 or abs(nn-N)>7: continue
                    m=lb==q; A.append((i,v,sm,kz,ar,float(c[m].mean()),float(z[m].mean()),float(z[m].max()),float(sd[m].mean()),float(foot[m].mean()) if v>=0 else 0.))
pd.DataFrame(A,columns="id v sm kz area c z ztop sd hit".split()).to_pickle(S+f"/search/soft/t3_{part}.pkl"); pd.Series(done).to_csv(S+f"/search/soft/t3_{part}.ids",index=False,header=False); print(part,len(done),"of",len(I[part::np_]),"windows",round(time.time()-t0),"s")
