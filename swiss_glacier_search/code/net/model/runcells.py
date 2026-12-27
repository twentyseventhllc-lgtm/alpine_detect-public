"""runcells.py NAME WHICH(train|test) OUT.csv [n=300] [lo=-3] [seconds=600] [skip=0]: runs the network over stored whole cells and writes the strongest places: year,cE,cN,row,col,E,N,z,on(ice + 60 m) and one line per cell in OUT.cells.csv (seen km2 on ice + 60 m). Even over the years."""
import os; os.environ["OMP_NUM_THREADS"]="1"
from infer import *; import pandas as pd,time; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; from split import side
z_=np.load(S+"/search/out/icenow.npz"); MK=cv2.dilate(z_["M"].astype(np.uint8),np.ones((13,13),np.uint8))>0; gE,gN=float(z_["E0"]),float(z_["N1"])
def on(E,N): return bool(MK[int((gN-N)/10),int((E-gE)/10)])
def maskkm(e,n,valid):
    """km2 of the cell (200 x 200 m) that lies on ice + 60 m and has a picture"""
    m=MK[int((gN-n-200)/10):int((gN-n)/10),int((e-gE)/10):int((e-gE)/10)+20]; v=cv2.resize(valid[60:2060,60:2060].astype(np.float32),(20,20),interpolation=cv2.INTER_AREA); return float((m*v).sum()*1e-4)
if __name__=="__main__":
    name,which,out=sys.argv[1:4]; opt=dict(a.split("=") for a in sys.argv[4:]); n=int(opt.get("n",300)); lo=float(opt.get("lo",-3)); lim=float(opt.get("seconds",600)); F=Finder(f"{ME}/w/{name}.pt"); X=pd.read_csv(ME+"/cells/index.csv").drop_duplicates(["year","E","N"]); X=X[[side(a,b)==which for a,b in zip(X.E,X.N)]]; X=X[X.valid>.02].sample(frac=1,random_state=5); X["k"]=X.groupby("year").cumcount(); X=X.sort_values(["k","year"]).iloc[int(opt.get("skip",0)):][:n]; t0=time.time(); A=[]; C=[]
    def save():
        pd.DataFrame(A,columns="year,cE,cN,row,col,E,N,z,on".split(",")).to_csv(out,index=False); pd.DataFrame(C,columns="year,cE,cN,flight,km2".split(",")).to_csv(out.replace(".csv",".cells.csv"),index=False)
    for i,r in enumerate(X.itertuples()):
        if time.time()-t0>lim: print("time limit"); break
        img=cv2.imread(f"{ME}/cells/{r.year}_{r.E}_{r.N}.jpg")
        if img is None: continue
        img=img[...,::-1].copy(); valid=cv2.erode((img.max(2)>12).astype(np.uint8) if r.valid<.999 else np.ones(img.shape[:2],np.uint8),np.ones((3,3),np.uint8))>0
        if r.valid<.999: valid=cv2.morphologyEx(valid.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))>0
        z=F.heat(img,valid); C.append((r.year,r.E,r.N,r.flight,round(maskkm(r.E,r.N,valid),4)))
        for a,b,s in peaks(z,lo,most=60):
            if not(60<=a<2060 and 60<=b<2060): continue
            E,N=r.E-6+b*.1,r.N+206-a*.1; A.append((r.year,r.E,r.N,round(a),round(b),round(E,1),round(N,1),round(s,2),int(on(E,N))))
        if i%50==49: save(); print(i+1,"cells",round(time.time()-t0),"s",len(A),"places",flush=True)
    save(); C=pd.DataFrame(C,columns="year,cE,cN,flight,km2".split(",")); A=pd.DataFrame(A,columns="year,cE,cN,row,col,E,N,z,on".split(",")); print(len(C),"cells",round(C.km2.sum(),2),"km2 on ice + 60 m;",round((time.time()-t0)/max(len(C),1),2),"s per cell; numbers at 2,5,10,20,50 per km2:",[round(float(np.sort(A[A.on==1].z.values)[::-1][min(int(k*C.km2.sum()),(A.on==1).sum()-1)]),2) for k in (2,5,10,20,50)])
