"""t9_pairs.py: test of to25(): the same stable ground as glacier flight, as glacier flight turned into the 25 cm look, and as real 25 cm photo: spectrum measure of sample.py and a sheet (fit/pairs_look.jpg)"""
import sys,pickle; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from style25 import *; import pandas as pd; cv2.setNumThreads(1); R=pickle.load(open(O+"/fit/pairs.pkl","rb"))+pickle.load(open(O+"/fit/pairs2.pkl","rb"))
def spec(a):
    g=a.astype(np.float32).mean(2); g=np.log(g+8); g-=cv2.GaussianBlur(g,(0,0),12); h=g.shape[0]; w=np.hanning(h)[:,None]*np.hanning(g.shape[1]); f=np.abs(np.fft.fftshift(np.fft.fft2(g*w)))**2; q=np.hypot(*np.meshgrid(np.fft.fftshift(np.fft.fftfreq(g.shape[1])),np.fft.fftshift(np.fft.fftfreq(h)))); e=[float(f[(q>=l)&(q<m)].mean()) for l,m in ((.04,.08),(.1,.15),(.15,.2),(.2,.25),(.25,.3),(.3,.4),(.4,.5))]; return [x/e[0] for x in e[1:]]
A=[]; P=[]; rng=np.random.default_rng(3); seen={}
for i in rng.permutation(len(R)):
    r=R[i]
    if r["kry"].min(2).mean()>235 or (r["kry"].max(2)==0).mean()>.02: continue
    for y,s in r["std"].items():
        if (s.max(2)==0).mean()>.02 or seen.get(y,0)>=3: continue
        seen[y]=seen.get(y,0)+1; a=r["kry"][:640,:640]; t=to25(a,r["flight"],y,rng); b=s[:640,:640]; A+=[(y,"glacier flight",*spec(a),a.mean(),a.std()),(y,"turned",*spec(t),t.mean(),t.std()),(y,"25 cm photo",*spec(b),b.mean(),b.std())]
        if seen[y]<=1 or (y in(2023,2025) and seen[y]<=2): P.append(np.hstack([np.pad(cv2.resize(x[200:360,200:360],(420,420),interpolation=cv2.INTER_CUBIC),((0,6),(0,6),(0,0))) for x in (a,t,b)])); cv2.putText(P[-1],f"{r['flight'][4:8]} -> {y}",(6,20),0,.6,(255,255,0),2)
D=pd.DataFrame(A,columns="year,what,f10,f15,f20,f25,f30,f40,mean,std".split(",")); print(D.groupby("what")[["f10","f15","f20","f25","f30","f40","mean","std"]].median().round(4).to_string()); print(D.groupby(["year","what"])[["f10","f15","f20","f25","f30","f40","mean","std"]].median().round(4).to_string()); P=P[:12]; n=len(P)//2; cv2.imwrite(O+"/fit/pairs_look.jpg",np.hstack([np.vstack(P[:n]),np.vstack(P[n:2*n])])[...,::-1],[1,88]); print(len(P))
