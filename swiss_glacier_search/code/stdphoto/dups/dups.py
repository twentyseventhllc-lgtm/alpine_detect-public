"""dups.py: which photo years of a 1 km tile are the same picture? Compares the small overviews (about 3 m pixels) of all years of every tile that holds never flown cells, separately for every 200 m cell.
Writes dups.csv: tE,tN,yA,yB,E,N,corr,diff  (corr of the high-passed brightness, diff = median difference after matching brightness)"""
import sys,os,csv; S="/data/glacier_work"; sys.path[:0]=[S+"/search/stdphoto",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,tifffile,fastread,std; from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1); C=pd.read_csv(S+"/search/net/passes/never.csv"); G=C.groupby(["tE","tN"]); T=std.tiles()
def small(u):
    for k in range(4):
        try:
            t=tifffile.TiffFile(fastread.Remote(u)); p=[x for x in t.pages if not int(x.subfiletype)&4]; q=min(p,key=lambda x:abs(x.imagelength-312) if x.imagelength>=300 else 1e9); return fastread.window(u,q,0,0,q.imagelength,q.imagewidth,2)[...,:3].astype(np.float32)
        except Exception as e:
            if k==3: return None
def one(k):
    v=T.get(k); 
    if not v or len({a for a,_ in v})<2: return []
    I=[(y,small(u)) for y,u in v[:4]]; O=[]; cells=[(int(e),int(n)) for e,n in zip(G.get_group(k).E,G.get_group(k).N)]
    for i in range(len(I)):
        for j in range(i+1,len(I)):
            a,b=I[i][1],I[j][1]
            if a is None or b is None or a.shape!=b.shape: O+= [(k[0],k[1],I[i][0],I[j][0],e,n,np.nan,np.nan) for e,n in cells]; continue
            ga,gb=a.mean(2),b.mean(2); ha,hb=ga-cv2.GaussianBlur(ga,(0,0),3),gb-cv2.GaussianBlur(gb,(0,0),3); s=a.shape[0]/1000
            for e,n in cells:
                c0,r0=int((e-k[0]*1000)*s),int((k[1]*1000+1000-n-200)*s); w=int(200*s); x,y=ha[r0:r0+w,c0:c0+w].ravel(),hb[r0:r0+w,c0:c0+w].ravel()
                cc=float(np.corrcoef(x,y)[0,1]) if x.std()>1e-3 and y.std()>1e-3 else np.nan; O.append((k[0],k[1],I[i][0],I[j][0],e,n,round(cc,4),round(float(np.median(np.abs(x-y))),2)))
    return O
if __name__=="__main__":
    K=list(G.groups); n=int(sys.argv[1]) if len(sys.argv)>1 else len(K); K=K[:n]; R=[]
    with ThreadPoolExecutor(4) as ex:
        for i,o in enumerate(ex.map(one,K)):
            R+=o
            if i%200==199: print(i+1,len(K),flush=True)
    pd.DataFrame(R,columns="tE,tN,yA,yB,E,N,corr,diff".split(",")).to_csv("dups.csv",index=False); print("done",len(K),len(R))
