"""fetchg.py SECONDS [workers]: original infrared windows (16 x 16 m) of the groups in cand.csv -> win.db (k, npz)"""
import sys,json,time,sqlite3,io,numpy as np,pandas as pd
sys.path.insert(0,"/data/glacier_work/search"); from multiprocessing import Pool
K=None
def one(a):
    global K
    import fastread
    if K is None: K={k["id"]:k for k in json.load(open("/data/glacier_work/search/kry_all.json"))}
    i,E,N,f=a
    try:
        d=fastread.read(K[f]["nrgb"],E-8,N-8,E+8,N+8,conns=3); b=io.BytesIO(); im=np.asarray(d["img"]); im=im.astype(np.uint16)*(257 if im.dtype==np.uint8 else 1); np.savez_compressed(b,img=im,E0=d["E0"],N1=d["N1"],res=d["res"]); return i,b.getvalue(),None
    except Exception as e: return i,None,repr(e)[:120]
if __name__=="__main__":
    T=float(sys.argv[1]); W=int(sys.argv[2]) if len(sys.argv)>2 else 6; L=pd.read_csv("cand.csv"); c=sqlite3.connect("win.db",timeout=60); c.execute("create table if not exists w(k integer primary key,z blob)"); have={r[0] for r in c.execute("select k from w")}
    J=[(int(r.k_),r.E,r.N,r.flight) for r in L.itertuples() if int(r.k_) not in have]; t=time.time(); n=bad=0; print("to do",len(J),"have",len(have),flush=True)
    with Pool(W) as p:
        for i,z,e in p.imap_unordered(one,J,chunksize=2):
            if z is None: bad+=1; print("bad",i,e,flush=True) if bad<6 else None
            else: c.execute("insert or replace into w values(?,?)",(i,z)); n+=1
            if n%50==0: c.commit()
            if time.time()-t>T: p.terminate(); break
    c.commit(); print("done",n,"bad",bad,"left",len(J)-n-bad,f"{time.time()-t:.0f} s")
