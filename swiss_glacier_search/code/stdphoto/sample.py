"""sample.py N: random places on ice + 60 m (weight = area): sharpness and brightness of the newest countrywide photo; for comparison the same for glacier flights. -> sample.csv, sample.jpg"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,json,time,numpy as np,pandas as pd,cv2,rasterio; from rasterio.windows import from_bounds; from concurrent.futures import ThreadPoolExecutor
S="/data/glacier_work/search/"; O=S+"stdphoto/"; n=int(sys.argv[1]); rng=np.random.default_rng(5); os.environ["GDAL_DISABLE_READDIR_ON_OPEN"]="EMPTY_DIR"; os.environ["CPL_VSIL_CURL_ALLOWED_EXTENSIONS"]=".tif"
C=pd.read_csv(O+"cells.csv"); T=pd.read_csv(O+"tiles.csv").sort_values("year").drop_duplicates(["tE","tN"],keep="last"); C=C.merge(T[["tE","tN","year","href"]],on=["tE","tN"]); s=C.sample(n=n,weights=C.km2,random_state=5)
K={k["id"]:k["rgb"] for k in json.load(open(S+"kry_all.json")) if k["rgb"]}; F=pd.concat([pd.read_csv(f"{S}net/data/cells_{y}.csv",keep_default_na=False).assign(year=y) for y in (2022,2023,2024)]).sample(n=n//2,random_state=3)
J=[("std",int(r.year),r.E+100,r.N+100,r.href) for r in s.itertuples()]+[("kry",int(r.year),r.E+100,r.N+100,K.get(r.f1)) for r in F.itertuples()]
def spec(a):
    g=a.astype(np.float32).mean(2); g=np.log(g+8); g-=cv2.GaussianBlur(g,(0,0),12); h=g.shape[0]; w=np.hanning(h)[:,None]*np.hanning(g.shape[1]); f=np.abs(np.fft.fftshift(np.fft.fft2(g*w)))**2; q=np.hypot(*np.meshgrid(np.fft.fftshift(np.fft.fftfreq(g.shape[1])),np.fft.fftshift(np.fft.fftfreq(h)))); return [float(f[(q>=l)&(q<m)].mean()) for l,m in ((.04,.08),(.1,.15),(.15,.2),(.2,.25),(.25,.3),(.3,.4),(.4,.5))]
def job(j):
    try:
        with rasterio.open("/vsicurl/"+j[4]) as d:
            r=d.res[0]; a=d.read([1,2,3],window=from_bounds(j[2]-20,j[3]-20,j[2]+20,j[3]+20,d.transform),boundless=True,fill_value=0).transpose(1,2,0)
        if a.dtype!=np.uint8: a=(a/256).astype(np.uint8)
        if r>.15: a=cv2.resize(a,(400,400))
        a=a[:400,:400]; e=spec(a); return [j[0],j[1],j[2],j[3],round(r,3),float(np.median(a)),float(a.std(axis=(0,1)).mean()),float((a.min(2)>200).mean()),float((a.max(2)==0).mean())]+[round(x/e[0],5) for x in e[1:]],a
    except Exception as x: return [j[0],j[1],j[2],j[3],0]+[np.nan]*10,None
t0=time.time()
with ThreadPoolExecutor(8) as p: R=list(p.map(job,J))
D=pd.DataFrame([r[0] for r in R],columns="kind,year,E,N,res,med,std,white,empty,f10,f15,f20,f25,f30,f40".split(",")); D.to_csv(O+"sample.csv",index=False); print(len(D),"places",round(time.time()-t0),"s, failed",D.med.isna().sum()); print(D.groupby(["kind","year"])[["med","std","white","empty","f10","f15","f20","f25","f30","f40"]].median().round(4).to_string()); print(D.groupby(["kind","year"]).size().to_dict())
P=[]
for (r,a),j in zip(R,J):
    if a is None or j[0]!="std": continue
    b=a[100:300,100:300]; lo,hi=np.percentile(b,[.5,99.5]); b=(np.clip((b.astype(np.float32)-lo)/max(hi-lo,20),0,1)*255).astype(np.uint8)[...,::-1].copy(); cv2.putText(b,f"{j[1]} f25 {r[12]:.3f}",(4,14),0,.42,(0,0,0),3); cv2.putText(b,f"{j[1]} f25 {r[12]:.3f}",(4,14),0,.42,(255,255,255),1); P.append(b)
P=P[:54]; P+=[np.zeros((200,200,3),np.uint8)]*(-len(P)%9); cv2.imwrite(O+"sample.jpg",np.vstack([np.hstack(P[i:i+9]) for i in range(0,len(P),9)]),[1,88])
