import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,pandas as pd,fastread; from nirsweep3 import K; from colscan import to_rgb; from concurrent.futures import ThreadPoolExecutor
P=pd.read_csv(S+"/search/score/people/people.csv"); q=P[(P.certainty>=.85)&P.surface.isin(["clean ice","dirty ice","debris","snow"])].copy()
q["orange"]=q.clothes.astype(str).str.contains("red|orange",case=False); q["sit"]=q.sure_by.astype(str).str.contains("sit|kneel|crouch|rest|pack",case=False)
print(q[q.sit][["E","N","flight","kind","clothes","sure_by"]].to_string()[:2500]); g=P[P.kind=="gear"]; print(g[["E","N","flight","certainty","surface","clothes","sure_by"]].to_string()[:1800])
L=[(2654826.5,1155272.1,"kry-2025-09-18t11020000","FINSTERAAR")]+[(r.E,r.N,r.flight,"sit "+str(r.clothes)) for r in q[q.sit].head(5).itertuples()]+[(r.E,r.N,r.flight,str(r.clothes)+" "+str(r.surface)) for r in q[q.orange&~q.sit].sort_values("flight",ascending=False).iloc[::3].head(9).itertuples()]+[(r.E,r.N,r.flight,"gear "+str(r.clothes)) for r in g.head(5).itertuples()]
def one(t):
    E,N,k,lab=t; d=fastread.read(K[k]["nrgb"],E-9,N-9,E+9,N+9,conns=2); a=d["img"].astype(np.float32); x=to_rgb(d["img"],"NRGB").astype(np.float32); x=x/np.median(x.reshape(-1,3),0); g4=np.median(a.reshape(-1,4),0); c=a/g4; comp=np.dstack([c[...,0],c[...,1],c[...,2]]); r=d["res"]; cx,cy=int((E-d["E0"])/r),int((d["N1"]-N)/r); h=int(2.5/r)
    f=lambda z,lo,hi:cv2.resize((np.clip((z[cy-h:cy+h,cx-h:cx+h]-lo)/(hi-lo),0,1)**.8*255).astype(np.uint8),(300,300),interpolation=cv2.INTER_CUBIC)
    im=np.hstack([f(x,.25,1.7),f(comp,.2,2.1)]); cv2.putText(im,lab[:40],(5,15),0,.45,(0,0,0),3,cv2.LINE_AA); cv2.putText(im,lab[:40],(5,15),0,.45,(255,255,0),1,cv2.LINE_AA); cv2.putText(im,k[4:14]+" 5 m",(5,293),0,.4,(255,255,0),1,cv2.LINE_AA); return im
with ThreadPoolExecutor(4) as ex: I=list(ex.map(one,L))
while len(I)%4: I.append(np.zeros_like(I[0]))
im=np.vstack([np.hstack(I[i:i+4]) for i in range(0,len(I),4)]); cv2.imwrite(S+"/search/own/cmp_people.jpg",cv2.resize(im,None,fx=.8,fy=.8,interpolation=cv2.INTER_AREA)[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90]); print(im.shape)
J=[cv2.imread(S+"/search/score/check/keep_%02d.jpg"%i) for i in (7,11,12,13,16,9)]; W=1368; J=[cv2.copyMakeBorder(j[:446],0,0,0,W-min(W,j.shape[1]),cv2.BORDER_CONSTANT)[:,:W] for j in J]; z=np.vstack(J); cv2.imwrite(S+"/search/own/keep_rest.jpg",cv2.resize(z,None,fx=.72,fy=.72,interpolation=cv2.INTER_AREA),[cv2.IMWRITE_JPEG_QUALITY,88])
