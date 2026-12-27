"""sheet.py OUT.jpg LIST.csv A B : one row of 4 pictures per place from the ORIGINAL infrared file: natural 5 m, strong 5 m, infrared as red 5 m, natural 16 m. LIST needs k_,E,N,flight. windows come from win.db (k_) or are fetched"""
import sys,json,io,sqlite3,numpy as np,pandas as pd,cv2,os
sys.path.insert(0,"/data/glacier_work/search")
def load(c,k,r=None,K={}):
    if c is not None and k is not None:
        z=c.execute("select z from w where k=?",(int(k),)).fetchone()
        if z: d=np.load(io.BytesIO(z[0])); return d["img"].astype(np.float32),float(d["E0"]),float(d["N1"]),float(d["res"])
    if r is None: return None
    import fastread
    if not K: K.update({k["id"]:k for k in json.load(open("/data/glacier_work/search/kry_all.json"))})
    d=fastread.read(K[r.flight]["nrgb"],r.E-8,r.N-8,r.E+8,r.N+8,conns=4); return np.asarray(d["img"]).astype(np.float32),d["E0"],d["N1"],d["res"]
def order(a,fl): return a[...,[3,0,1,2]] if "kry-2026" in fl else a
def tiles(a,E0,N1,res,E,N,Z=230,small=5.,big=16.):
    v=(a.max(-1)>0); ir=a[...,0]; rgb=a[...,1:4]; cx,cy=(E-E0)/res,(N1-N)/res; h,w=v.shape
    g=np.median(rgb[v],0) if v.any() else np.ones(3); rgb=rgb*(118/np.maximum(g,1)); y=np.log((rgb+3)/121); l=y.mean(2,keepdims=True); st=np.exp(np.clip(l*1.1,-1.6,1.1)+np.clip((y-l)*2.4,-1.2,1.2))*108; gi=np.median(ir[v]) if v.any() else 1; fr=np.dstack([ir*118/max(gi,1),rgb[...,0],rgb[...,1]])
    def cut(q,z): s=Z/(z/res); M=np.float32([[s,0,Z/2-cx*s],[0,s,Z/2-cy*s]]); return np.clip(cv2.warpAffine(np.float32(q),M,(Z,Z),flags=cv2.INTER_CUBIC),0,255).astype(np.uint8)
    return [cut(rgb,small),cut(st,small),cut(fr,small),cut(rgb,big)]
if __name__=="__main__":
    out,lst,A,B=sys.argv[1],sys.argv[2],int(sys.argv[3]),int(sys.argv[4]); cols=int(sys.argv[5]) if len(sys.argv)>5 else 2; L=pd.read_csv(lst).iloc[A:B]; c=sqlite3.connect("file:/data/glacier_work/search/clust/win.db?mode=ro",uri=True) if (len(sys.argv)<=6 or sys.argv[6]!="nodb") else None; R=[]
    for r in L.itertuples():
        w=load(c,getattr(r,"k_",None),r)
        if w is None: continue
        a,E0,N1,res=w; a=order(a,r.flight); T=np.hstack([np.pad(t,((0,3),(0,3),(0,0))) for t in tiles(a,E0,N1,res,r.E,r.N)]); T=T.copy(); cv2.putText(T,f"{r.k_} {r.E:.1f}/{r.N:.1f} {r.flight[4:14]}",(4,14),0,.42,(255,0,255),1,cv2.LINE_AA); R.append(T)
    while len(R)%cols: R.append(np.zeros_like(R[0]))
    im=np.vstack([np.hstack(R[i:i+cols]) for i in range(0,len(R),cols)]); cv2.imwrite(out,im[...,::-1],[1,90]); print(out,im.shape,len(R))
