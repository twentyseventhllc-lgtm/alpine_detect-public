"""bands.py SECONDS N [par=6] [seed=0]: training ground from the raw photo files. One band = 2 rows of file blocks = 512 x 10000 pixels = 51.2 m x 1 km of one tile and year, read with one request; the compressed blocks are kept as they are.
-> bands/b_NNN.pkl (lists of dict: tE,tN,year,E0,N1,tables,blk=[80 x bytes],mask share), bands/index.csv; goes on after a stop.
   class Bands: windows(i,r,c,h,w) decodes only the blocks that are needed"""
import sys,os,time,pickle,glob; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); import numpy as np,cv2; O="/data/glacier_work/search/stdphoto"; S="/data/glacier_work"; BD=O+"/bands"
z_=np.load(S+"/search/out/icenow.npz"); MK=cv2.dilate(z_["M"].astype(np.uint8),np.ones((13,13),np.uint8))>0; gE,gN=float(z_["E0"]),float(z_["N1"])
def on(E,N): return bool(MK[int((gN-N)/10),int((E-gE)/10)])
def dec(b,tables):
    import imagecodecs; return imagecodecs.jpeg8_decode(b,tables=tables,colorspace="YCBCR",outcolorspace="RGB")
class Bands:
    def __init__(s,pat=BD+"/b_*.pkl"): s.pat=pat; s.f=[]; s.B=[]; s.load()
    def load(s):
        """the files are only opened when needed; the list keeps (file, number in the file)"""
        import pandas as pd; s.I=pd.read_csv(BD+"/index.csv"); s.keep={}
    def get(s,i):
        r=s.I.iloc[i]; f=r.file
        if f not in s.keep:
            if len(s.keep)>=4: s.keep.pop(next(iter(s.keep)))
            s.keep[f]=pickle.load(open(f"{BD}/{f}","rb"))
        return s.keep[f][int(r.pos)]
    @staticmethod
    def window(b,r,c,h,w):
        """pixels r..r+h (0..512), c..c+w (0..10000) of a band"""
        out=np.zeros((h,w,3),np.uint8)
        for j in range(r//256,(r+h-1)//256+1):
            for i in range(c//256,(c+w-1)//256+1):
                q=b["blk"][j*40+i]
                if not q: continue
                a=dec(q,b["tables"]); y0,x0=j*256-r,i*256-c; ya,xa=max(0,y0),max(0,x0); yb,xb=min(h,y0+a.shape[0]),min(w,x0+a.shape[1]); out[ya:yb,xa:xb]=a[ya-y0:yb-y0,xa-x0:xb-x0]
        return out
if __name__=="__main__":
    from std import *; from split25 import side; import pandas as pd,threading; from concurrent.futures import ThreadPoolExecutor
    lim,N=float(sys.argv[1]),int(sys.argv[2]); opt=dict(a.split("=") for a in sys.argv[3:]); par=int(opt.get("par",6)); seed=int(opt.get("seed",0)); os.makedirs(BD,exist_ok=True); rng=np.random.default_rng(seed); nv=pd.read_csv(S+"/search/net/passes/never.csv"); nt=nv.groupby(["tE","tN"]).km2.sum().to_dict(); J=[]
    for (tE,tN),v in tiles().items():
        r0,c0=int((gN-(tN+1)*1000)/10),int((tE*1000-gE)/10); m=MK[r0:r0+100,c0:c0+100]                                   # 10 m squares of ice + 60 m in the tile
        cand=[]
        for k in range(1,19):                                                                                     # band = file blocks k*2, k*2+1 -> metres from the top
            y0=k*51.2; q=m[int(y0//10):int((y0+51.2)//10)+1]; sh=float(q.mean()); n1=(tN+1)*1000-y0
            if sh>.2 and all(side(tE*1000+e,n1-51.2)=="train" and side(tE*1000+e,n1)=="train" for e in (0,400,800)): cand.append((k,sh))
        if not cand: continue
        for y,u in v: new=(y==v[0][0]); J.append((tE,tN,y,u,cand,(1.0 if new and nt.get((tE,tN),0)>.02 else .45 if new else .22)))
    w=np.array([j[5] for j in J]); o=np.argsort(-np.log(rng.random(len(J)))/w); J=[J[i] for i in o]; have=set()
    if os.path.exists(BD+"/index.csv"): q=pd.read_csv(BD+"/index.csv"); have=set(zip(q.tE,q.tN,q.year,q.k)); nf=len(glob.glob(BD+"/b_*.pkl"))
    else: open(BD+"/index.csv","w").write("file,pos,tE,tN,year,k,E0,N1,share,new,MB\n"); nf=0
    done_t={(a,b,c) for a,b,c,_ in have}; J=[j for j in J if (j[0],j[1],j[2]) not in done_t][:N]; print(len(J),"bands to read; by year",pd.Series([j[2] for j in J]).value_counts().sort_index().to_dict(),flush=True); t0=time.time(); lk=threading.Lock(); buf=[]; st=[0,0,0.]
    def flush():
        global buf,nf
        if not buf: return
        b,buf=buf,[]; f=f"b_{nf:03d}.pkl"; nf+=1; pickle.dump([x[0] for x in b],open(f"{BD}/{f}.tmp","wb"),protocol=5); os.replace(f"{BD}/{f}.tmp",f"{BD}/{f}"); open(BD+"/index.csv","a").write("".join(f"{f},{i},{x[1]}\n" for i,x in enumerate(b)))
    def one(j):
        tE,tN,y,u,cand,_=j
        if time.time()-t0>lim: return
        try:
            r=np.random.default_rng([seed,tE,tN,y]); p_=np.array([s for _,s in cand]); k,sh=cand[r.choice(len(cand),p=p_/p_.sum())]; p=page(u)[1][0]; of,ct=p.dataoffsets,p.databytecounts; ids=[(k*2+a)*40+i for a in (0,1) for i in range(40)]; ok=[i for i in ids if ct[i]]; a0=min(of[i] for i in ok); a1=max(of[i]+ct[i] for i in ok)
            if a1-a0>6e6: raise IOError("blocks not together")
            d=b""; q=a0
            while q<a1: n=min(2_500_000,a1-q); d+=fastread.rng(u,q,n); q+=n
            blk=[d[of[i]-a0:of[i]-a0+ct[i]] if ct[i] else b"" for i in ids]; E0,N1=tE*1000.,(tN+1)*1000-k*51.2; tb=p.jpegtables; b=dict(tE=tE,tN=tN,year=y,k=k,E0=E0,N1=N1,tables=tb,blk=blk); dec(blk[45],tb)
            with lk:
                buf.append((b,f"{tE},{tN},{y},{k},{E0},{N1:.1f},{sh:.3f},{int(y==tiles()[(tE,tN)][0][0])},{len(d)/1e6:.2f}")); st[0]+=1; st[2]+=len(d)/1e6
                if len(buf)>=20: flush()
                if st[0]%100==0: print(st[0],"bands",st[1],"errors",round(st[2]),"MB",round(time.time()-t0),"s",flush=True)
        except Exception as x: st[1]+=1; print("ERR",j[:3],repr(x)[:100],flush=True)
    with ThreadPoolExecutor(par) as p: list(p.map(one,J))
    flush(); print("END",st,round(time.time()-t0),"s")
