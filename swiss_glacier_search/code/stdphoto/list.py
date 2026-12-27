"""list.py: all 1 km tiles of the countrywide photos (swissimage-dop10) that touch today's ice + 60 m, with the years there are -> tiles.csv (E,N in km, year, km2 of ice + 60 m); cells.csv (200 m cells with km2 on ice + 60 m)"""
import json,re,urllib.request,time,numpy as np,pandas as pd,cv2; from concurrent.futures import ThreadPoolExecutor
S="/data/glacier_work/search/"; O=S+"stdphoto/"
z=np.load(S+"out/icenow.npz"); M0=z["M"].astype(np.uint8); M=(cv2.dilate(M0,np.ones((13,13),np.uint8))>0); gE,gN=float(z["E0"]),float(z["N1"]); print("mask",M.shape,gE,gN,"ice km2",M0.sum()*1e-4,"with 60 m",M.sum()*1e-4)
e0=int(np.ceil(gE/200)*200); n1=int(np.floor(gN/200)*200); C=[]
for n in range(n1-200,int(gN-M.shape[0]*10)+1,-200):
    r=int(round((gN-n-200)/10)); b=M[r:r+20]; b0=M0[r:r+20]
    if not b.any(): continue
    c0=int(round((e0-gE)/10)); w=(b.shape[1]-c0)//20; s=b[:,c0:c0+w*20].reshape(20,w,20).sum((0,2)); s0=b0[:,c0:c0+w*20].reshape(20,w,20).sum((0,2))
    for i in np.nonzero(s)[0]: C.append((e0+int(i)*200,n,s[i]*1e-4,s0[i]*1e-4))
C=pd.DataFrame(C,columns=["E","N","km2","ice"]); C["tE"]=C.E//1000; C["tN"]=C.N//1000; C.to_csv(O+"cells.csv",index=False); T=C.groupby(["tE","tN"])[["km2","ice"]].sum().reset_index(); print("cells",len(C),"km2",round(C.km2.sum(),1),"tiles",len(T))
def ll(E,N): y,x=(E-2600000)/1e6,(N-1200000)/1e6; return (2.6779094+4.728982*y+.791484*y*x+.1306*y*x*x-.0436*y**3)*100/36,(16.9023892+3.238272*x-.270978*y*y-.002528*x*x-.0447*y*y*x-.0140*x**3)*100/36
B=sorted({(int(a)//5,int(b)//5) for a,b in zip(T.tE,T.tN)}); print("blocks",len(B)); need={(int(a),int(b)) for a,b in zip(T.tE,T.tN)}
def block(b):
    a,c=ll(b[0]*5000+20,b[1]*5000+20),ll(b[0]*5000+4980,b[1]*5000+4980); u=f"https://data.geo.admin.ch/api/stac/v0.9/collections/ch.swisstopo.swissimage-dop10/items?bbox={min(a[0],c[0]):.6f},{min(a[1],c[1]):.6f},{max(a[0],c[0]):.6f},{max(a[1],c[1]):.6f}&limit=100"; R=[]
    while u:
        for t in range(5):
            try: d=json.load(urllib.request.urlopen(u,timeout=60)); break
            except Exception as x: time.sleep(1.5*(t+1)); d=None
        if d is None: return b,None
        for f in d["features"]:
            m=re.match(r"swissimage-dop10_(\d{4})_(\d+)-(\d+)$",f["id"])
            if m and (int(m[2]),int(m[3])) in need: h=[x["href"] for k,x in f["assets"].items() if "_0.1_" in k]; R.append((int(m[2]),int(m[3]),int(m[1]),h[0] if h else ""))
        u=next((l["href"] for l in d.get("links",[]) if l["rel"]=="next"),None)
    return b,R
t0=time.time(); L=[]; bad=[]
with ThreadPoolExecutor(5) as p:
    for b,R in p.map(block,B):
        if R is None: bad.append(b)
        else: L+=R
L=pd.DataFrame(L,columns=["tE","tN","year","href"]).drop_duplicates(["tE","tN","year"]).merge(T,on=["tE","tN"]); L.to_csv(O+"tiles.csv",index=False); print("tile-years",len(L),"failed blocks",bad,round(time.time()-t0),"s"); print(L.groupby("year").agg(tiles=("km2","size"),km2=("km2","sum")).round(0).to_string()); m=L.groupby(["tE","tN"]).year.max(); q=T.merge(m.rename("last").reset_index(),on=["tE","tN"],how="left"); print("latest year: km2 of ice + 60 m",q.groupby("last").km2.sum().round(0).to_dict(),"none",round(q[q["last"].isna()].km2.sum(),1))
