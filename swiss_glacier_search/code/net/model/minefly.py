"""minefly.py NAME SECONDS N_PER_YEAR [key=value ...]: reads new whole cells of the training blocks from the servers, searches them with the version w/NAME.pt and keeps only the pictures (21.6 x 21.6 m) of the strongest places, so that many more cells can be used than there is room for.
keys: most=16 places of a cell, conns=6, years=2018,...,2024, seed=0, km=.012 least ice in the cell
-> hardp/NAME_NNN.pkl (list of cells: year,E,N,flight,km2,places [(row,col,E,N,number,first number)],jpg), hardp/places.csv, hardp/cells.csv; can be started again (cells already read are left out)"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,pickle,time,threading,queue; ME=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,ME); from second import *; import pandas as pd; from runcells import on,maskkm,side; from cells_fetch import grab; S="/data/glacier_work"; HP=ME+"/hardp"
if __name__=="__main__":
    name,lim,npy=sys.argv[1],float(sys.argv[2]),int(sys.argv[3]); opt=dict(a.split("=",1) for a in sys.argv[4:]); os.makedirs(HP,exist_ok=True); most=int(opt.get("most",16)); conns=int(opt.get("conns",6)); km0=float(opt.get("km",.012)); X=pd.read_csv(ME+"/cells/index.csv"); have={(int(a),int(b),int(c)) for a,b,c in zip(X.year,X.E,X.N)}
    if os.path.exists(HP+"/cells.csv"): q=pd.read_csv(HP+"/cells.csv"); have|={(int(a),int(b),int(c)) for a,b,c in zip(q.year,q.cE,q.cN)}
    J=[]
    for y in opt.get("years","2018,2019,2020,2021,2022,2023,2024").split(","):
        T=pd.read_csv(f"{S}/search/net/data/cells_{y}.csv"); T=T[(T.res1<=.12)&(T.c1>.5)&(T.km2>km0)]; T=T.sample(frac=1,random_state=int(y)*7+int(opt.get("seed",0))); T=T[[(int(y),int(a),int(b)) not in have and side(a,b)=="train" for a,b in zip(T.E,T.N)]].head(npy); J+=[(i,int(y),int(a),int(b),c) for i,(a,b,c) in enumerate(zip(T.E,T.N,T.f1))]
    J=[j[1:] for j in sorted(J)]; print(len(J),"cells",flush=True); Q=queue.Queue(3); t0=time.time(); stop=[0]
    def reader():
        for j in J:
            if stop[0]: break
            try: Q.put((j,*grab(j[3],j[1],j[2],conns=conns)))
            except Exception as x: print("ERR",j,repr(x)[:90],flush=True)
        Q.put(None)
    threading.Thread(target=reader,daemon=True).start(); F=open_net(f"{ME}/w/{name}.pt"); B=[]; A=[]; C=[]; n=0; k=len([f for f in os.listdir(HP) if f.endswith(".pkl")])
    def save():
        global B,A,C,k
        if B: pickle.dump(B,open(f"{HP}/{name}_{k:03d}.tmp","wb"),protocol=5); os.replace(f"{HP}/{name}_{k:03d}.tmp",f"{HP}/{name}_{k:03d}.pkl"); k+=1; pd.DataFrame(A,columns="part,idx,j,year,cE,cN,row,col,E,N,z,z1".split(",")).to_csv(HP+"/places.csv",mode="a",header=not os.path.exists(HP+"/places.csv"),index=False); pd.DataFrame(C,columns="year,cE,cN,flight,km2,net".split(",")).to_csv(HP+"/cells.csv",mode="a",header=not os.path.exists(HP+"/cells.csv"),index=False); B,A,C=[],[],[]
    while time.time()-t0<lim:
        g=Q.get()
        if g is None: break
        (y,e,m,f),img,v=g; n+=1
        if img is None: C.append((y,e,m,f,0.,name)); continue
        va=np.ones(img.shape[:2],bool) if v>.999 else cv2.morphologyEx(cv2.erode((img.max(2)>12).astype(np.uint8),np.ones((3,3),np.uint8)),cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))>0; km=maskkm(e,m,va); P=[]
        for a,b,z,z1 in find(F,img,va):
            if len(P)>=most or z<-20: break
            if 60<=a<2060 and 60<=b<2060:
                E,N=e-6+b*.1,m+206-a*.1
                if on(E,N): P.append((int(round(a)),int(round(b)),round(E,1),round(N,1),round(z,3),round(z1,3)))
        G=cv2.copyMakeBorder(img,108,108,108,108,cv2.BORDER_REFLECT_101); jp=[cv2.imencode(".jpg",G[r:r+216,c:c+216][...,::-1],[cv2.IMWRITE_JPEG_QUALITY,96,cv2.IMWRITE_JPEG_SAMPLING_FACTOR,0x111111])[1].tobytes() for r,c,*_ in P]
        A+=[(k,len(B),j,y,e,m,*p) for j,p in enumerate(P)]; B.append(dict(year=y,E=e,N=m,flight=f,km2=km,places=P,jpg=jp)); C.append((y,e,m,f,round(km,5),name))
        if len(B)>=25: save(); print(n,"cells",round(time.time()-t0),"s",round((time.time()-t0)/n,2),"s per cell",flush=True)
    stop[0]=1; save(); print("END",n,"cells",round(time.time()-t0),"s",flush=True); os._exit(0)
