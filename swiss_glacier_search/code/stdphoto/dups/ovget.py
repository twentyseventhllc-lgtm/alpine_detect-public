"""ovget.py [workers]: keeps the small overview (about 3 m pixels) of every photo year of every 1 km tile that holds never flown or partly covered cells -> ov.db (table ov: tE,tN,year,h,w,jpg). Goes on after a stop. Used for: which years are the same picture, and which year has the least snow."""
import sys,sqlite3,time; S="/data/glacier_work"; sys.path[:0]=[S+"/search/stdphoto",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,tifffile,fastread,std; from concurrent.futures import ThreadPoolExecutor
cv2.setNumThreads(1); W=int(sys.argv[1]) if len(sys.argv)>1 else 6; C=pd.concat([pd.read_csv(S+"/search/net/passes/never.csv")[["E","N"]],pd.read_csv(S+"/search/net/passes/extra25.csv")[["E","N"]]]); K=sorted({(int(e)//1000,int(n)//1000) for e,n in zip(C.E,C.N)}); T=std.tiles()
db=sqlite3.connect("ov.db"); db.execute("create table if not exists ov(tE int,tN int,year int,h int,w int,jpg blob,primary key(tE,tN,year))"); have={tuple(r) for r in db.execute("select tE,tN,year from ov")}
J=[]
for k in K:
    seen=set()
    for y,u in T.get(k,[]):
        if y in seen: continue
        seen.add(y)
        if (*k,y) not in have: J.append((*k,y,u))
def get(j):
    for k in range(4):
        try:
            t=tifffile.TiffFile(fastread.Remote(j[3])); p=[x for x in t.pages if not int(x.subfiletype)&4]; q=min(p,key=lambda x:x.imagelength if x.imagelength>=300 else 1e9); a=fastread.window(j[3],q,0,0,q.imagelength,q.imagewidth,2)[...,:3]; return j,a.shape,cv2.imencode(".jpg",np.ascontiguousarray(a[...,::-1]),[cv2.IMWRITE_JPEG_QUALITY,95])[1].tobytes()
        except Exception as e:
            if k==3: return j,None,str(e)[:100]
            time.sleep(1.5*2**k)
t0=time.time(); print(len(K),"tiles",len(J),"pictures to get",flush=True); bad=0
with ThreadPoolExecutor(W) as ex:
    for i,(j,s,b) in enumerate(ex.map(get,J)):
        if s is None: bad+=1; print("ERR",j[:3],b,flush=True)
        else: db.execute("insert or replace into ov values(?,?,?,?,?,?)",(*j[:3],s[0],s[1],b))
        if i%200==199: db.commit(); print(i+1,len(J),round(time.time()-t0),"s",flush=True)
db.commit(); print("done",len(J),"bad",bad,round(time.time()-t0),"s")
