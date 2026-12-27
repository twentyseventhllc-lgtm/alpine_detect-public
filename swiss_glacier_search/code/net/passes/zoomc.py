"""zoomc.py TAG OUT_PREFIX i,i,i,... : larger view of chosen entries of the compact pages (no key read): 5 m natural | 5 m strong colour | 16 m natural, 3 x 8 per picture"""
import sys,sqlite3,numpy as np,cv2
P="/data/glacier_work/search/net/passes/"; d=sqlite3.connect(f"{P}pagesc_{sys.argv[1]}/data.db"); I=[int(x) for x in sys.argv[3].split(",")]; Z=192; T=[]
for i in I:
    q=d.execute("select jpg from crops where i=?",(i,)).fetchone()
    f=cv2.imdecode(np.frombuffer(q[0],np.uint8),1).astype(np.float32); w=f.reshape(-1,3); w=w[w.max(1)>6]; md=np.maximum(np.median(w,0),1); m=max(md.mean(),8.); c=f[55:105,55:105]; n=np.clip(f*(118/m),0,255); g=np.median((f[45:115,45:115]+4).reshape(-1,3),0); y=np.log((c+4)/g); l=y.mean(2,keepdims=True); s=np.exp(np.clip(l*1.2,-1.6,1.1)+np.clip((y-l)*2.6,-1.2,1.2))*108
    r=lambda a,inter: cv2.resize(np.clip(a,0,255).astype(np.uint8),(Z,Z),interpolation=inter); a=r(n[55:105,55:105],cv2.INTER_CUBIC); b=r(s,cv2.INTER_CUBIC); e=r(n,cv2.INTER_CUBIC); q=int(Z*5/16); o=(Z-q)//2; cv2.rectangle(e,(o,o),(o+q,o+q),(0,255,255),1)
    h=np.full((15,3*Z+4,3),235,np.uint8); cv2.putText(h,str(i),(3,12),0,.45,(0,0,0),1,cv2.LINE_AA); k=np.zeros((Z,2,3),np.uint8); T.append(cv2.copyMakeBorder(np.vstack([h,np.hstack([a,k,b,k,e])]),0,2,0,6,cv2.BORDER_CONSTANT))
for k in range(0,len(T),24):
    t=T[k:k+24]; t+=[np.zeros_like(T[0])]*((-len(t))%3); im=np.vstack([np.hstack(t[j:j+3]) for j in range(0,len(t),3)]); cv2.imwrite(f"{sys.argv[2]}_{k//24}.jpg",im,[1,88]); print(f"{sys.argv[2]}_{k//24}.jpg",im.shape)
