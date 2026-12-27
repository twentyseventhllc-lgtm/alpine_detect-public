"""t8_noise.py: noise of the 25 cm photos on the smoothest 32 x 32 patches, by brightness and year -> fit/noise.json"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,json; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from bands import *; import pandas as pd; cv2.setNumThreads(1); B=Bands(); rng=np.random.default_rng(1); R=[]; G4=lambda a:cv2.GaussianBlur(a,(0,0),3.)
for y,g in B.I.groupby("year"):
    for i in g.sample(min(len(g),22),random_state=1).sort_values(["file","pos"]).index:
        b=B.get(i)
        for _ in range(7):
            r,c=int(rng.integers(0,384)),int(rng.integers(0,9872)); a=B.window(b,r,c,128,128).astype(np.float32)
            if (a.max(2)==0).any(): continue
            Y=a@np.array([.299,.587,.114],np.float32); Cb=(a[...,2]-Y)*.564; Cr=(a[...,0]-Y)*.713; H=[z-G4(z) for z in (Y,Cb,Cr)]; ac=lambda h,k:float((h[:,k:]*h[:,:-k]).mean()/max((h*h).mean(),1e-6))
            for yy in range(0,128,32):
                for xx in range(0,128,32): s=np.s_[yy:yy+32,xx:xx+32]; R.append((y,float(Y[s].mean()),*[float(h[s].std()) for h in H],ac(H[0][s],1),ac(H[0][s],2),ac(H[1][s],1),ac(H[1][s],2),ac(H[2][s],1),float(np.abs(G4(Y)[s]-Y[s].mean()).mean())))
R=pd.DataFrame(R,columns="year,L,Y,Cb,Cr,a1,a2,b1,b2,c1,rough".split(",")); R["bin"]=pd.cut(R.L,[0,45,75,105,140,180,215,256],labels=[30,60,90,122,160,198,235]); O_={}
for y,g in R.groupby("year"):
    t=[]
    for l,q in g.groupby("bin",observed=True):
        if len(q)<25: continue
        k=q[q.Y<=q.Y.quantile(.12)]; t.append((int(l),len(q),*k[["Y","Cb","Cr","a1","a2","b1","c1"]].median().round(3)))
    O_[str(y)]=t; print(y); print(pd.DataFrame(t,columns="L,n,Y,Cb,Cr,a1,a2,b1,c1".split(",")).to_string(index=False))
json.dump(O_,open(O+"/fit/noise.json","w"))
z=rng.standard_normal((400,400)).astype(np.float32)
for s in (.5,.7,.9,1.1,1.3,1.6,2.): q=cv2.GaussianBlur(z,(0,0),s); h=q-G4(q); print("white noise blurred by",s,"-> lag 1, 2:",round(float((h[:,1:]*h[:,:-1]).mean()/(h*h).mean()),2),round(float((h[:,2:]*h[:,:-2]).mean()/(h*h).mean()),2),"rest of the noise after the high pass",round(float(h.std()/q.std()),2))
