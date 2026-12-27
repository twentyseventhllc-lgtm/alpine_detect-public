"""ground25.py: what kind of ground lies round every painted thing of a set (ring of 1.5 to 5 m in the untouched picture) -> ground_SET.csv (id,n,ground,B,rough,sat). Rule: snow = bright (median above 175) and smooth or slightly rough; rubble or rock = rough (brightness changes over 1 m larger than 9 % of the brightness) or brownish; ice = the rest (grey, bluish, smooth). Shade is told apart by the painter's own column light"""
import os,sys; os.environ["OMP_NUM_THREADS"]="1"; import numpy as np,cv2,pandas as pd; O="/data/glacier_work/search/stdphoto"; s=sys.argv[1] if len(sys.argv)>1 else "test25"; org="win" if s=="test25" else s+"_org"; T=pd.read_csv(f"{O}/{s}.csv"); R=[]; yy,xx=np.mgrid[-50:51,-50:51]; d=np.hypot(yy,xx); ring=(d>15)&(d<50)
for w,g in T.groupby("id"):
    a=cv2.imread(f"{O}/{org}/{w}.png")[...,::-1].astype(np.float32); a=cv2.copyMakeBorder(a,50,50,50,50,cv2.BORDER_CONSTANT); m=a.mean(2); h=cv2.GaussianBlur(m,(0,0),1.5)-cv2.GaussianBlur(m,(0,0),8)
    for r in g.itertuples():
        q=a[r.row:r.row+101,r.col:r.col+101]; k=ring&(q.max(2)>0)
        if k.sum()<500: R.append((w,r.n,"?",0,0,0)); continue
        c=np.median(q[k],0); B=float(c.mean()); t=float(h[r.row:r.row+101,r.col:r.col+101][k].std())/max(B,20); s_=float((c[0]-c[2])/max(B,1)); R.append((w,r.n,"snow" if B>175 and t<.09 else "rubble" if t>.075 or s_>.10 else "ice",round(B,1),round(t,3),round(s_,3)))
D=pd.DataFrame(R,columns="id,n,ground,B,rough,warm".split(",")); D.to_csv(f"{O}/ground_{s}.csv",index=False); print(D.ground.value_counts().to_dict()); print(D.groupby("ground")[["B","rough","warm"]].describe().round(2).to_string())
