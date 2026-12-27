"""cellyears.py : from ov.db, for every 200 m cell of never.csv + extra25.csv and every photo year: snow (share of sunlit snow = all three colours above 200), white (above 170 and hardly coloured), dark (below 45), mean brightness, texture; and for every pair of years corr = correlation of the fine pattern (1 = the same picture).
-> cellyears.csv (E,N,year,snow,white,dark,mean,tex,rank), pairs.csv (E,N,yA,yB,corr)"""
import sqlite3,sys,time; S="/data/glacier_work"; import numpy as np,cv2,pandas as pd; cv2.setNumThreads(1); t0=time.time()
a=pd.read_csv(S+"/search/net/passes/never.csv"); a["set"]="never"; b=pd.read_csv(S+"/search/net/passes/extra25.csv"); b["set"]="extra"; C=pd.concat([a[["E","N","km2","ice","set"]],b[[c for c in ("E","N","km2","ice","set") if c in b]]]).drop_duplicates(["E","N"]); C["tE"]=(C.E//1000).astype(int); C["tN"]=(C.N//1000).astype(int); db=sqlite3.connect("file:ov.db?mode=ro",uri=True); R=[]; P=[]
for (tE,tN),g in C.groupby(["tE","tN"]):
    I=[(y,cv2.imdecode(np.frombuffer(j,np.uint8),1)[...,::-1]) for y,j in db.execute("select year,jpg from ov where tE=? and tN=? order by year desc",(tE,tN))]
    H=[]
    for k,(y,im) in enumerate(I):
        x=im.astype(np.float32); mn,mx=x.min(2),x.max(2); gy=x.mean(2); hp=gy-cv2.GaussianBlur(gy,(0,0),2.5); H.append((y,hp,gy)); s=im.shape[0]/1000; sn=mn>200; wh=(mn>170)&(mx-mn<30); dk=mx<45; no=(mx<=4)
        for e,n in zip(g.E,g.N):
            c0,r0=int(round((e-tE*1000)*s)),int(round((tN*1000+1000-n-200)*s)); w=int(round(200*s)); q=np.s_[r0:r0+w,c0:c0+w]; R.append((int(e),int(n),y,sn[q].mean(),wh[q].mean(),dk[q].mean(),gy[q].mean(),np.abs(hp[q]).mean(),k+1,no[q].mean()))
    for i in range(len(H)):
        for j in range(i+1,len(H)):
            if H[i][1].shape!=H[j][1].shape: continue
            s=H[i][1].shape[0]/1000
            for e,n in zip(g.E,g.N):
                c0,r0=int(round((e-tE*1000)*s)),int(round((tN*1000+1000-n-200)*s)); w=int(round(200*s)); q=np.s_[r0:r0+w,c0:c0+w]; x,y=H[i][1][q].ravel(),H[j][1][q].ravel(); P.append((int(e),int(n),H[i][0],H[j][0],float(np.corrcoef(x,y)[0,1]) if x.std()>.05 and y.std()>.05 else np.nan))
R=pd.DataFrame(R,columns="E,N,year,snow,white,dark,mean,tex,rank,hole".split(",")).round(3); P=pd.DataFrame(P,columns="E,N,yA,yB,corr".split(",")).round(3); R.to_csv("cellyears.csv",index=False); P.to_csv("pairs.csv",index=False); print(len(R),len(P),round(time.time()-t0),"s")
