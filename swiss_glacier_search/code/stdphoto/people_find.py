"""people_find.py SECONDS: looks for living people on the 25 cm photos without the network: small dark compact dots on snow (20 cm overview) at busy places, all years -> people/cand.csv (area,year,E,N,contrast,size) and people/win_AREA_YEAR_k.png (64 m windows, 10 cm pixels, ranked by the number of dots); to be checked by eye"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,time; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import cv2,pandas as pd,fastread,cache; from split25 import side; cv2.setNumThreads(1); lim=float(sys.argv[1]); t0=time.time(); fastread.pool(4); cache.use(O+"/store_people.db"); PD=O+"/people"
AREAS=dict(jungfraujoch=(2641700,1155000,2643800,1156100),breithorn=(2620600,1086600,2624200,1088000),titlis=(2675000,1180300,2677000,1181400),diavolezza=(2793000,1141600,2795200,1143600),aletsch=(2649000,1143000,2650200,1144200),weissmies=(2643000,1108300,2644600,1109500),konkordia=(2646200,1149600,2648200,1150600),tsanfleuron=(2581600,1129800,2584000,1131000),rhone=(2672200,1158700,2673000,1159700),plainemorte=(2602200,1136000,2604200,1137000),allalin=(2634600,1099200,2636200,1101000),corvatsch=(2782200,1142200,2783600,1143600),ebnefluh=(2643600,1155300,2645000,1156400),theodul=(2620400,1088400,2623200,1090400),gorner=(2628400,1091400,2630200,1092600),huefi=(2700000,1184000,2701000,1185000))
f=PD+"/cand.csv"; have=set()
if os.path.exists(f): q=pd.read_csv(f); have=set(zip(q.area,q.year))
def years(b): return sorted({y for a in range(b[0]//1000,(b[2]-1)//1000+1) for c in range(b[1]//1000,(b[3]-1)//1000+1) for y,_ in tiles().get((a,c),[])},reverse=True)
for name,b in AREAS.items():
    ys=years(b); print(name,side(b[0],b[1]),ys,flush=True)
    for y in ys:
        if (name,y) in have or time.time()-t0>lim: continue
        R=[]; seen=set(); sn=[]
        for bx in range(b[0],b[2],500):
            for by in range(b[1],b[3],500):
                q=(bx,by,min(bx+500,b[2]),min(by+500,b[3]))
                try: a,v,Y=read(q[0]-4,q[1]-4,q[2]+4,q[3]+4,1,y,4)
                except Exception as x: print("ERR",name,y,q,repr(x)[:90],flush=True); continue
                seen|=Y; g=a.astype(np.float32).mean(2); s=cv2.GaussianBlur(g,(0,0),.8); m=cv2.blur(cv2.medianBlur(cv2.resize(a,None,fx=.25,fy=.25,interpolation=cv2.INTER_AREA).max(2),11),(3,3)); m=cv2.resize(m,(g.shape[1],g.shape[0]),interpolation=cv2.INTER_LINEAR).astype(np.float32); snow=(m>150)&v; sn.append(snow.mean())
                if snow.mean()<.02: continue
                d=((s<m*.86)&snow); n,lb,st,ce=cv2.connectedComponentsWithStats(d.astype(np.uint8),connectivity=8); I=cv2.blur(d.astype(np.float32),(27,27)); mn=np.full(n,9.); k=d; np.minimum.at(mn,lb[k],s[k]/m[k]); xi=np.clip(ce[:,0].astype(int),0,d.shape[1]-1); yi=np.clip(ce[:,1].astype(int),0,d.shape[0]-1); ok=(st[:,4]>=3)&(st[:,4]<=70)&(np.maximum(st[:,2],st[:,3])<=16)&(I[yi,xi]<.12)&(mn<.80); ok[0]=False
                for i in np.flatnonzero(ok):
                    E,N=q[0]-4+ce[i,0]*.2,q[3]+4-ce[i,1]*.2
                    if q[0]<=E<q[2] and q[1]<=N<q[3]: R.append((name,y,round(E,1),round(N,1),round(float(mn[i]),2),int(st[i,4])))
        if y not in seen: continue
        pd.DataFrame(R or [(name,y,0,0,1,0)],columns="area,year,E,N,contrast,size".split(",")).to_csv(f,mode="a",header=not os.path.exists(f),index=False); print(name,y,"snow",round(float(np.mean(sn)),2),"dots",len(R),round(time.time()-t0),"s",flush=True)
