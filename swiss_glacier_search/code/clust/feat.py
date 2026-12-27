"""feat.py: measures for every window of win.db: pieces that glow in infrared, their number near the middle and further out, their colours -> feat.csv"""
import sqlite3,io,sys,numpy as np,pandas as pd,cv2; from multiprocessing import Pool
cv2.setNumThreads(1); D="file:/data/glacier_work/search/clust/win.db?mode=ro"
def one(j):
    k,E,N,fl=j; c=sqlite3.connect(D,uri=True,timeout=120); z=c.execute("select z from w where k=?",(k,)).fetchone(); c.close()
    if not z: return None
    d=np.load(io.BytesIO(z[0])); a=d["img"].astype(np.float32); E0,N1,r=float(d["E0"]),float(d["N1"]),float(d["res"]); a=a[...,[3,0,1,2]] if "kry-2026" in fl else a; v=a.max(-1)>0
    if v.mean()<.5: return None
    b=cv2.GaussianBlur(a,(0,0),.8*.1/r if r<.15 else .5); q=b[...,0]/np.maximum((b[...,1]+b[...,2])/2,1); bg=cv2.medianBlur(cv2.resize(np.where(v,q,np.median(q[v])).astype(np.float32),None,fx=1/8,fy=1/8,interpolation=cv2.INTER_AREA),5); bg=cv2.medianBlur(bg,5); q=q/np.maximum(cv2.resize(bg,(q.shape[1],q.shape[0]),interpolation=cv2.INTER_LINEAR),1e-3); q[~v]=1
    g=np.median(b[v],0); rel=b/np.maximum(g,1); n,L,st,ce=cv2.connectedComponentsWithStats(((q>1.35)&v).astype(np.uint8),8); P=[]
    for i in range(1,n):
        s=st[i,4]*r*r
        if s<.04: continue
        y0,y1,x0,x1=st[i,1],st[i,1]+st[i,3],st[i,0],st[i,0]+st[i,2]; m=L[y0:y1,x0:x1]==i; w=rel[y0:y1,x0:x1][m]; qq=q[y0:y1,x0:x1][m]; x,y=E0+(ce[i][0]+.5)*r-E,N1-(ce[i][1]+.5)*r-N; t=np.argsort(-w[:,1:].sum(1))[:max(2,len(w)//3)]; P.append((np.hypot(x,y),s,qq.mean(),*w.mean(0),*w[t].mean(0),x,y))
    if not P: return None
    P=np.array(P); I=P[P[:,0]<=2.6]; O=P[(P[:,0]>3.6)&(P[:,0]<=8)]
    if not len(I): return None
    # colour of pieces against the ground: a = log R/G, c = log B/G ; warm and cold pieces
    lr=np.log(np.maximum(I[:,4],.03)/np.maximum(I[:,5],.03)); lb=np.log(np.maximum(I[:,6],.03)/np.maximum(I[:,5],.03)); br=I[:,4:7].mean(1); lit=br>.45
    # colourful pixels of the infrared-bright area near the middle (sunlit)
    yy,xx=np.mgrid[:q.shape[0],:q.shape[1]]; near=np.hypot(E0+(xx+.5)*r-E,N1-(yy+.5)*r-N)<2.6; hot=near&(q>1.3)&v; h=rel[hot]; bright=h[:,1:].mean(1)>.5 if len(h) else np.zeros(0,bool); h=h[bright]
    if len(h): a1,a2=np.log(np.maximum(h[:,1],.05)/np.maximum(h[:,2],.05)),np.log(np.maximum(h[:,3],.05)/np.maximum(h[:,2],.05)); cold=((a2>.12)&(a1<.03)).sum()*r*r; warm=((a1>.15)&(a2<.0)).sum()*r*r; vio=((a1>.08)&(a2>.12)).sum()*r*r; green=((a1<-.05)&(a2<-.05)).sum()*r*r; pale=((h[:,1:].mean(1)>1.15)).sum()*r*r
    else: cold=warm=vio=green=pale=0.
    return dict(k_=k,n_in=len(I),a_in=I[:,1].sum(),n_out=len(O),a_out=O[:,1].sum(),qmax=I[:,2].max(),qmean=(I[:,2]*I[:,1]).sum()/I[:,1].sum(),amax=I[:,1].max(),lit=int(lit.sum()),lrmax=lr.max(),lrmin=lr.min(),lbmax=lb.max(),lbmin=lb.min(),cold=cold,warm=warm,vio=vio,green=green,pale=pale,brmax=br.max(),brmin=br.min(),snow=float((b[...,1:].mean(-1)[v]>.62*65535).mean()),gR=g[1],gG=g[2],gB=g[3])
if __name__=="__main__":
    L=pd.read_csv("cand.csv"); J=[(int(r.k_),r.E,r.N,r.flight) for r in L.itertuples()]
    with Pool(2) as p: R=[x for x in p.imap_unordered(one,J,chunksize=16) if x]
    F=pd.DataFrame(R).merge(L,on="k_"); F.to_csv("feat.csv",index=False); print(len(F)); print(F[F.k_==613].T.to_string())
