"""t4_mtf.py: transfer function of the countrywide photo against the sharp glacier flight on the same stable ground (fit/pairs.pkl): square root of the ratio of the power spectra of brightness (log), and of the colour bands Cb, Cr; per year"""
import pickle,sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); import numpy as np,cv2; O="/data/glacier_work/search/stdphoto"
R=pickle.load(open(O+"/fit/pairs.pkl","rb")); n=512; w=np.hanning(n)[:,None]*np.hanning(n); fx=np.fft.fftfreq(n); q=np.hypot(*np.meshgrid(fx,fx)); ED=np.array([.008,.016,.03,.045,.06,.08,.1,.12,.14,.16,.18,.2,.225,.25,.28,.32,.36,.4,.45,.5]); ix=np.digitize(q,ED)
def sp(g): 
    o=[]
    for r in (0,512):
        for c in (0,512): a=g[r:r+n,c:c+n]; a=a-cv2.GaussianBlur(a,(0,0),25); F=np.abs(np.fft.fft2(a*w))**2; o.append(np.array([F[ix==k].mean() for k in range(1,len(ED))]))
    return np.array(o)
def bands(a):
    a=a.astype(np.float32); Y=a@np.array([.299,.587,.114],np.float32); return dict(Y=np.log(Y+8)*100,Cb=(a[...,2]-Y)*.564/np.maximum(cv2.GaussianBlur(Y,(0,0),30),10)*100,Cr=(a[...,0]-Y)*.713/np.maximum(cv2.GaussianBlur(Y,(0,0),30),10)*100)
A={}
for r in R:
    k=bands(r["kry"]); K={b:sp(v) for b,v in k.items()}; ky=r["flight"][4:8]
    if r["kry"].min(2).mean()>235 or (r["kry"].max(2)==0).mean()>.02: continue
    for y,s in r["std"].items():
        if (s.max(2)==0).mean()>.02: continue
        t=bands(s); 
        for b in t:
            x=sp(t[b]); 
            for i in range(4): A.setdefault((b,y,ky),[]).append((x[i],K[b][i]))
print("middle of each band (cycles per 10 cm pixel):",((ED[1:]+ED[:-1])/2).round(3).tolist())
for b in ("Y","Cb","Cr"):
    print(b,"amplitude ratio std / glacier flight (median over places), scaled to 1 at the coarse bands")
    for (bb,y,ky),v in sorted(A.items()):
        if bb!=b or len(v)<16: continue
        rr=np.sqrt(np.array([x/np.maximum(k,1e-9) for x,k in v])); g=rr[:,:3].mean(1,keepdims=True); m=np.median(rr/g,0); print("  ",y,"vs kry",ky,len(v),"|",np.median(g).round(2),"|"," ".join(f"{z:.2f}" for z in m))
