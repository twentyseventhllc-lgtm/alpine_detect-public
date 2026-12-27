"""pages.py : second look at the 803 spots of 2024/2026 that the strict checker classed from small pictures only. 16 things a page (two beside each other): natural 4 m | strong colours 4 m | infrared as red 4 m (without infrared: colour only) | natural 15 m. 64 hidden painted bodies among them.
 -> z/page_NN.jpg, list.csv (page, index, E, N, flight), key_private.csv ; also data for zoom: win.pkl (index of windows)"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys; S="/data/glacier_work/search/r46/"; sys.path[:0]=[S,S+"check",S+"paint"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd,cv2,time; cv2.setNumThreads(1); from fetch46 import get; from meas46 import std; import painted46 as LP
G=S+"gap/"; Z=220; PER=16; t0=time.time()
def w(y,d,E,N,size,px):
    r=d["res"]; s=px/size; M=np.float32([[r*s,0,(d["E0"]-(E-size/2))*s],[0,r*s,((N+size/2)-d["N1"])*s]]); M[:,2]+=.5*r*s-.5; return np.clip(cv2.warpAffine(y.astype(np.float32),M,(px,px),flags=cv2.INTER_AREA if r*s<1 else cv2.INTER_CUBIC,borderValue=(0,0,0)),0,255).astype(np.uint8).copy()
def base(d,E,N,half=7.):
    x=d["img"].astype(np.float32); r=d["res"]; cx,cy=int((E-d["E0"])/r),int((d["N1"]-N)/r); q=int(half/r); a=np.s_[max(0,cy-q):cy+q,max(0,cx-q):cx+q]; g=x[a][d["valid"][a]]; g=g if len(g)>50 else x.reshape(-1,x.shape[2]); return x/np.maximum(np.median(g,0),1.)
def tiles(d,E,N,px=Z,sizes=(4,15)):
    y=base(d,E,N); four=y.shape[2]==4; c=y[...,1:4] if four else y[...,:3]; m=c.mean(2,keepdims=True); s0,s1=sizes; nat=np.clip((c*.46)**.75*255,0,255); lo=np.log(np.maximum(c,.03)); l=lo.mean(2,keepdims=True); st=np.clip(np.exp(np.clip(l*1.2,-1.6,1.1)+np.clip((lo-l)*2.6,-1.2,1.2))*105,0,255); A=[w(nat,d,E,N,s0,px),w(st,d,E,N,s0,px)]
    if four: f=np.log(np.maximum(cv2.GaussianBlur(y[...,:3],(0,0),.6),.03)); l=f[...,1:].mean(2,keepdims=True); A.append(w(np.clip(np.exp(np.clip(l*1.1,-1.6,1.)+np.clip((f-l)*1.6,-1.2,1.2))*105,0,255),d,E,N,s0,px))
    else: A.append(w(np.clip((c/np.maximum(m,.05)-.5)*255,0,255),d,E,N,s0,px))
    return A+[w(nat,d,E,N,s1,px)],four
def label(a,t,s=.42): (b,h),_=cv2.getTextSize(t,0,s,1); cv2.rectangle(a,(0,0),(b+6,h+7),(255,255,255),-1); cv2.putText(a,t,(3,h+3),0,s,(0,0,0),1,cv2.LINE_AA); return a
def bar(a,size,m): p=a.shape[0]; n=int(m*p/size); cv2.line(a,(p-8-n,p-8),(p-8,p-8),(255,0,255),2); cv2.putText(a,f"{m} m",(p-8-n,p-12),0,.34,(255,0,255),1,cv2.LINE_AA); return a
def ticks(a,l=8):
    p=a.shape[0]; h=p//2
    for u,v in (((h,18),(h,18+l)),((h,p-l),(h,p)),((0,h),(l,h)),((p-l,h),(p,h))): cv2.line(a,u,v,(255,0,255),1)
    return a
def window(q):
    if q.pid>=0: return LP.get(int(q.pid),int(q.pv))
    return get(q.flight,q.file,q.E,q.N)
def row(d,E,N,t,px=Z,sizes=(4,15)):
    A,four=tiles(d,E,N,px,sizes); A=[bar(ticks(label(a,x)),sizes[0] if i<3 else sizes[1],1 if i<3 and sizes[0]<9 else 5) for i,(a,x) in enumerate(zip(A,(t,"strong","infrared as red" if four else "colour only",f"{sizes[1]} m")))]; return cv2.copyMakeBorder(np.hstack(A),1,1,2,2,cv2.BORDER_CONSTANT,value=(0,0,0))
if __name__=="__main__":
    V=pd.read_csv(S+"check/verdicts.csv"); R=pd.read_csv(S+"check/real_flagged.csv").set_index("k"); V=V[V.check.str.startswith("small picture")]; V=V.assign(file=[R.file[k] for k in V.k],E=[R.E[k] for k in V.k],N=[R.N[k] for k in V.k],flight=[R.flight[k] for k in V.k],pid=-1,pv=-1,test=0)
    K=pd.read_csv(S+"key_private.csv"); T=K[(K.control=="yes")].sample(n=64,random_state=11); T=T.assign(test=1,k=-1); Q=pd.concat([V[["k","E","N","flight","file","pid","pv","test"]],T[["k","E","N","flight","file","pid","pv","test","kind","clothing","light"]]],ignore_index=True).sample(frac=1,random_state=3).reset_index(drop=True); Q["page"]=Q.index//PER; Q["index"]=Q.index%PER; Q.to_csv(G+"key_private.csv",index=False); print(len(Q),"things",Q.page.max()+1,"pages, tests",int(Q.test.sum()))
    for p,g in Q.groupby("page"):
        L=[]
        for q in g.itertuples():
            try: L.append(row(window(q),q.E,q.N,f"{q.page}-{q.index}"))
            except Exception as x: print("no picture",q.page,q.index,q.flight,repr(x)[:80]); L.append(np.full((Z+2,4*Z+4,3),200,np.uint8))
        while len(L)%2: L.append(np.full_like(L[0],255))
        cv2.imwrite(f"{G}z/page_{p:02d}.jpg",np.vstack([np.hstack(L[i:i+2]) for i in range(0,len(L),2)])[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,87])
    print("done",round(time.time()-t0),"s")
