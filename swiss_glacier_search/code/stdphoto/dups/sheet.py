"""sheet.py OUT.jpg n seed : overview of random never-flown cells in every photo year with the snow numbers"""
import sys,sqlite3,numpy as np,cv2,pandas as pd
R=pd.read_csv("cellyears.csv"); db=sqlite3.connect("file:ov.db?mode=ro",uri=True); N=pd.read_csv("../../net/passes/never.csv"); g=R.merge(N[["E","N","ice"]],on=["E","N"]); g=g[g.ice>.03]; k=g[["E","N"]].drop_duplicates().sample(int(sys.argv[2]),random_state=int(sys.argv[3])); rows=[]
for e,n in k.values:
    c=[]; tE,tN=e//1000,n//1000
    for y,j in db.execute("select year,jpg from ov where tE=? and tN=? order by year desc",(int(tE),int(tN))):
        im=cv2.imdecode(np.frombuffer(j,np.uint8),1); s=im.shape[0]/1000; c0,r0=int(round((e-tE*1000)*s)),int(round((tN*1000+1000-n-200)*s)); w=int(round(200*s)); q=cv2.resize(im[r0:r0+w,c0:c0+w],(150,150),interpolation=cv2.INTER_NEAREST); r=R[(R.E==e)&(R.N==n)&(R.year==y)].iloc[0]; b=np.full((16,150,3),255,np.uint8); cv2.putText(b,f"{y} s{r.snow:.2f} w{r.white:.2f} t{r.tex:.0f}",(1,12),0,.38,(0,0,0),1); c.append(np.vstack([b,q]))
    while len(c)<6: c.append(np.zeros((166,150,3),np.uint8))
    rows.append(np.hstack(c[:6]))
h=(len(rows)+1)//2; a=np.vstack(rows[:h]); b=np.vstack(rows[h:]+[np.zeros_like(rows[0])]*(h-len(rows[h:]))); cv2.imwrite(sys.argv[1],np.hstack([a,np.zeros((a.shape[0],8,3),np.uint8),b])); print(a.shape)
