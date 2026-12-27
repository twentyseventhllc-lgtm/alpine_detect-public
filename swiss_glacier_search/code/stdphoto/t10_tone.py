"""t10_tone.py: tone curves once more, only from pairs with the same amount of snow on both pictures; -> replaces C in fit/style_tone_sharp.json"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,pickle,json; sys.path.insert(0,"/data/glacier_work/search/net/paint"); import numpy as np,cv2,paintnet as PN; cv2.setNumThreads(1); O="/data/glacier_work/search/stdphoto"; PN._lib(); np.set_printoptions(linewidth=220,suppress=True,precision=2)
R=pickle.load(open(O+"/fit/pairs.pkl","rb"))+pickle.load(open(O+"/fit/pairs2.pkl","rb")); X=np.array(PN._L["styles"]["X"]); XP=np.array(PN._L["styles"]["XP"]); T={}; bq=lambda a:cv2.GaussianBlur(a.astype(np.float32),(0,0),1.8)[4::6,4::6]/255.; snow=lambda a:float((cv2.GaussianBlur(a,(0,0),2)[4::6,4::6].min(2)>195).mean()); pr=np.linspace(.004,.996,80); n=0
for r in R:
    k=r["kry"]
    if (k.max(2)==0).mean()>.02: continue
    s0=snow(k); st=PN.style(r["flight"]); kq=PN.to_light(bq(k),st)*PN.U
    for y,s in r["std"].items():
        if (s.max(2)==0).mean()>.02 or abs(snow(s)-s0)>.04 or s0>.6: continue
        sq=bq(s); t=np.array([np.interp(XP[1:20],np.quantile(kq[...,c],pr),np.quantile(sq[...,c],pr),left=np.nan,right=np.nan) for c in range(3)]); T.setdefault(y,[]).append(t); n+=1
print(n,"pairs",{y:len(v) for y,v in sorted(T.items())}); A=np.concatenate([np.array(v) for v in T.values()]); al=np.nanmedian(A,0); print("x  ",XP[1:20]); print("all"); print(al); print("25 % and 75 %"); print(np.nanquantile(A,.25,0)); print(np.nanquantile(A,.75,0)); print("count",np.isfinite(A).sum(0)[1])
for y in sorted(T): print(y,len(T[y])); print(np.nanmedian(np.array(T[y]),0))
pickle.dump((XP,T),open(O+"/fit/tone_pairs.pkl","wb"))
