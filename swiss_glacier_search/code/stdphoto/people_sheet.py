"""people_sheet.py AREA YEAR OUT.jpg "x,y;x,y;.." WIDTH [max=80] [skip=0] : candidates (dark dots found without the network) within WIDTH m of a path (metres from the lower left corner of the area) as numbered crops of 12 m, 10 cm pixels x 2"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import cv2,cache,fastread,pandas as pd,re; cache.use(O+"/store_people.db"); fastread.pool(3)
src=open(O+"/people_find.py").read(); AREAS=eval("dict("+src.split("AREAS=dict(",1)[1].split("\nf=",1)[0].rstrip()); area,y,out,poly,wd=sys.argv[1],int(sys.argv[2]),sys.argv[3],sys.argv[4],float(sys.argv[5]); mx=int(sys.argv[6]) if len(sys.argv)>6 else 80; sk=int(sys.argv[7]) if len(sys.argv)>7 else 0; b=AREAS[area]; P=np.array([[float(q) for q in p.split(",")] for p in poly.split(";")])+np.array(b[:2]); D=pd.read_csv(O+"/people/cand.csv"); D=D[(D.area==area)&(D.year==y)].reset_index(drop=True); XY=D[["E","N"]].values; ds=np.full(len(D),1e9); al=np.zeros(len(D)); L=0.
for p,q in zip(P[:-1],P[1:]):
    l=np.hypot(*(q-p)); t=np.clip(((XY-p)@(q-p))/l**2,0,1); d=np.hypot(*(XY-(p+t[:,None]*(q-p))).T); k=d<ds; ds[k]=d[k]; al[k]=L+t[k]*l; L+=l
D["ds"]=ds; D["al"]=al; D=D[ds<wd].sort_values("al"); print(area,y,len(D),"near the path"); D=D.iloc[sk:sk+mx]; C=[]; open(out.replace('.jpg','.txt'),'w').write('\n'.join(' '.join(map(str,D.index[i:i+10])) for i in range(0,len(D),10)))
for i,r in enumerate(D.itertuples()):
    a,v,_=read(np.floor(r.E*10)/10-6,np.floor(r.N*10)/10-6,np.floor(r.E*10)/10+6,np.floor(r.N*10)/10+6,0,y,3); lo,hi=np.percentile(a,[.2,99.8]); a=np.clip((a.astype(np.float32)-lo)/max(hi-lo,50)*255,0,255).astype(np.uint8); q=cv2.resize(a,(192,192),interpolation=cv2.INTER_CUBIC)[...,::-1].copy(); cv2.putText(q,str(r.Index),(3,13),0,.45,(0,0,0),3); cv2.putText(q,str(r.Index),(3,13),0,.45,(0,255,255),1); C.append(cv2.copyMakeBorder(q,1,1,1,1,cv2.BORDER_CONSTANT))
n=10
while len(C)%n: C.append(np.zeros_like(C[0]))
cv2.imwrite(out,np.vstack([np.hstack(C[i:i+n]) for i in range(0,len(C),n)]),[1,85])
