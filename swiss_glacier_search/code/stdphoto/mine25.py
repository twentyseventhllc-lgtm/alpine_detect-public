"""mine25.py NET.pt NAME SECONDS [part=0 parts=1] [half=0|1|all] [mode=a|b] [most=40]: searches the raw training bands (training blocks only, all years; bands of skip.csv left out) with a network and keeps the strongest places on ice + 60 m as hard examples -> hard25/places_NAME_PART.csv (file,pos,year,row,col,E,N,z,z1,w), hard25/bands_NAME_PART.csv (band, km2); goes on after a stop.
half: bands with even / odd number only, so that every round gets new ground first"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys,time; O="/data/glacier_work/search/stdphoto"; sys.path.insert(0,O); from bands import *; from look2 import *; import pandas as pd
net,name,lim=sys.argv[1],sys.argv[2],float(sys.argv[3]); opt=dict(a.split("=") for a in sys.argv[4:]); part,parts=int(opt.get("part",0)),int(opt.get("parts",1)); mode=opt.get("mode","a"); most=int(opt.get("most",40)); hf=opt.get("half","all"); os.makedirs(O+"/hard25",exist_ok=True); B=Bands(); I=B.I; sk=pd.read_csv(O+"/bands/skip.csv"); sk=set(zip(sk.file,sk.pos)); J=[i for i,(f,p) in enumerate(zip(I.file,I.pos)) if (f,p) not in sk and (hf=="all" or i%2==int(hf))]; w=I.year.map(lambda y:1. if y>=2023 else .5).values; r=np.random.default_rng(5); o=np.argsort(-np.log(r.random(len(I)))/w); J=[i for i in o if i in set(J)][part::parts]
fp,fb=f"{O}/hard25/places_{name}_{part}.csv",f"{O}/hard25/bands_{name}_{part}.csv"; done=set(pd.read_csv(fb).band) if os.path.exists(fb) else set(); F=open_net(net); F.crowd=(0.,2.); t0=time.time(); n=0; tk=0.
if mode=="b": from style25 import half
yy,xx=np.mgrid[0:51,0:1000]
def km(b): return np.array([[on(b["E0"]+(x+.5)*10,b["N1"]-(y+.5)*10) for x in range(100)] for y in range(5)])
for i in J:
    if i in done: continue
    if time.time()-t0>lim: print("time limit"); break
    b=B.get(i); m=km(b); k=float(m.sum())*1e-4; c0,c1=np.flatnonzero(m.any(0))[[0,-1]]*100; c0,c1=max(0,c0-60)//16*16,min(10000,c1+160); a=B.window(b,0,c0,512,c1-c0); v=np.ones(a.shape[:2],bool) if (a.max(2)==0).mean()<.002 else cv2.morphologyEx((a.max(2)>4).astype(np.uint8),cv2.MORPH_CLOSE,np.ones((15,15),np.uint8))>0
    if mode=="b": a=cv2.resize(half(np.ascontiguousarray(a)),(a.shape[1],a.shape[0]),interpolation=cv2.INTER_CUBIC)
    R=[]
    for r_,c_,z,z1 in F.find(np.ascontiguousarray(a),v,most=120):
        if z<-20 or len(R)>=most: break
        E,N=b["E0"]+(c_+c0)*.1,b["N1"]-r_*.1
        if 12<=r_<500 and on(E,N): R.append((I.file[i],int(I.pos[i]),b["year"],int(round(r_)),int(round(c_+c0)),round(E,1),round(N,1),round(z,3),round(z1,3),round(float(np.exp(np.clip((z+.2)*1.2,-3.,1.))),3)))
    if R: pd.DataFrame(R,columns="file,pos,year,row,col,E,N,z,z1,w".split(",")).to_csv(fp,mode="a",header=not os.path.exists(fp),index=False)
    pd.DataFrame([(i,b["year"],round(k,5))],columns=["band","year","km2"]).to_csv(fb,mode="a",header=not os.path.exists(fb),index=False); n+=1; tk+=k
    if n%50==0: print(time.strftime("%H:%M:%S"),n,"bands",round(tk,2),"km2",round((time.time()-t0)/n,2),"s each",flush=True)
P=pd.read_csv(fp); K=pd.read_csv(fb).km2.sum(); z=np.sort(P.z.values)[::-1]; print("END",n,round(K,2),"km2; numbers at 1,2,5,10,20,50 per km2",[round(float(z[min(len(z)-1,max(0,int(round(q*K))-1))]),2) for q in (1,2,5,10,20,50)])
