import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from t7_sun import *; cv2.setNumThreads(1)
W=pd.read_csv(D+"windows.csv"); W=W[(W.valid>.98)&(W.res<.15)&(W.set=="train")].sample(260,random_state=2); R=[]; A=np.radians(np.arange(100,261,4)); e,n=np.sin(A),np.cos(A)
for r in W.itertuples():
    a=cv2.imread(D+r.file); a=a[...,::-1]; az,el=PN.sun(r.E,r.N,r.flight); M=moments(a,1.8); f=(M[0]*e**3+3*M[1]*e*e*n+3*M[2]*e*n*n+M[3]*n**3)/max(M[4],1e-9); i=int(np.argmax(np.abs(f))); j=int(np.argmax(f)); k=int(np.argmin(f)); R.append((az,el,np.degrees(A[i]),abs(f[i]),np.degrees(A[j]),np.degrees(A[k])))
R=np.array(R); w=lambda x:(x-R[:,0]+180)%360-180
for nme,c in (("strongest either sign",2),("largest",4),("smallest",5)): d=w(R[:,c]); print(nme,"within 30:",(abs(d)<30).mean().round(2),"within 50:",(abs(d)<50).mean().round(2),"median abs",np.median(abs(d)).round(0))
d=w(170.); print("always 170 deg: within 30",(abs(d)<30).mean().round(2),"within 50",(abs(d)<50).mean().round(2),np.median(abs(d)).round(0)); print("sun az quantiles",np.quantile(R[:,0],[0,.1,.25,.5,.75,.9,1]).round(0),"height",np.quantile(R[:,1],[0,.1,.5,.9,1]).round(0)); q=R[:,3]>np.quantile(R[:,3],.5); d=w(R[:,2]); print("clear half within 30:",(abs(d)[q]<30).mean().round(2))
