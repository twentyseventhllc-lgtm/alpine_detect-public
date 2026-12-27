"""specks.py: even the smallest red specks of a small area on one flight (excess of red against the ground 4 m around), without the blue-violet edges of shadows"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, cv2, pandas as pd
from kry import items, read
from kscan import rgb8
def specks(img,res,x0,y1,thr=5.,amin=6.):
    a=cv2.GaussianBlur(img[...,:3].astype(np.float32),(0,0),max(.3,.08/res)); lab=cv2.cvtColor((a/255).clip(0,1),cv2.COLOR_RGB2LAB); k=(int(4/res)|1,)*2; A=lab[...,1]-cv2.blur(lab[...,1],k); s=A; sd=1.4826*np.median(np.abs(s-np.median(s))); m=((s>thr*sd)&(A>amin)&(lab[...,2]>-1.1*lab[...,1]-0)&(lab[...,0]>24)&(lab[...,1]>.75*np.abs(lab[...,2]))); n,l,st,c=cv2.connectedComponentsWithStats(m.astype(np.uint8),connectivity=8); R=[]
    for i in range(1,n):
        w=l==i; yy,xx=np.nonzero(w); v=s[yy,xx]; j=v.argmax(); y,x=yy[j],xx[j]; P=np.c_[xx,yy]*res; L=np.ptp(P@np.array([np.cos(np.linspace(0,np.pi,18,endpoint=False)),np.sin(np.linspace(0,np.pi,18,endpoint=False))]),0).max()+res; R.append(dict(E=x0+(xx.mean()+.5)*res,N=y1-(yy.mean()+.5)*res,px=len(xx),size=L,a=A[y,x],b=lab[y,x,2],L=lab[y,x,0],s=s[y,x]/sd))
    return (pd.DataFrame(R).sort_values("a",ascending=False).reset_index(drop=True) if R else pd.DataFrame(columns=["E","N","px","size","a","b","L","s"])),sd
def on(fid,E0,N0,E1,N1,kind=None,**k):
    f=[f for f in items(E0-150,N0-150,E1+150,N1+150) if f["id"]==fid][0]; kind=kind or ("rgb" if f["rgb"] else "nrgb"); d=read(f[kind],E0,N0,E1,N1); im=rgb8(f,d) if d["img"].dtype!=np.uint8 else d["img"]; return specks(im,d["res"],d["E0"],d["N1"],**k)
if __name__=="__main__":
    E0,N0,E1,N1=2624880,1089740,2625140,1089980
    for i,k in (("kry-2021-08-14t10490000",None),("kry-2023-08-21t09070000",None),("kry-2024-08-20t10560000",None),("kry-2025-09-06t10400000",None),("kry-2025-09-06t10480000","nrgb")):
        t,sd=on(i,E0,N0,E1,N1,k); print("==",i,k or "",len(t),"noise %.2f"%sd); print(t.head(16).round(2).to_string(index=False))
    from finder import read_window
    p=read_window(2023,E0,N0,E1,N1); t,sd=specks(p.img,p.res,p.transform.c,p.transform.f); print("== standard 7 Sep 2023",p.res,len(t),"noise %.2f"%sd); print(t.head(16).round(2).to_string(index=False))
