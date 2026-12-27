"""cand_sheet.py OUT.jpg SPEC [SPEC ...]  with SPEC = area:year:x0:y0:x1:y1:cmax:max (metres in the area): numbered 12 m crops of the dark dots, strongest first; numbers go to OUT.txt as area_year:index"""
import os; os.environ["OMP_NUM_THREADS"]="1"
import sys; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from std import *; import cv2,cache,fastread,pandas as pd; cache.use(O+"/store_people.db"); fastread.pool(3); src=open(O+"/people_find.py").read(); AREAS=eval("dict("+src.split("AREAS=dict(",1)[1].split("\nf=",1)[0].rstrip()); D0=pd.read_csv(O+"/people/cand.csv"); C=[]; L=[]
for sp in sys.argv[2:]:
    area,y,x0,y0,x1,y1,cm,mx=sp.split(":"); y=int(y); b=AREAS[area]; D=D0[(D0.area==area)&(D0.year==y)].reset_index(drop=True); D=D[D.E.between(b[0]+float(x0),b[0]+float(x1))&D.N.between(b[1]+float(y0),b[1]+float(y1))&(D.contrast<float(cm))].sort_values("contrast"); print(sp,len(D)); keep=[]
    for r in D.itertuples():
        if all((r.E-q.E)**2+(r.N-q.N)**2>9 for q in keep): keep.append(r)
        if len(keep)>=int(mx): break
    for r in keep:
        e,n=np.floor(r.E*10)/10,np.floor(r.N*10)/10; a,v,_=read(e-6,n-6,e+6,n+6,0,y,3); lo,hi=np.percentile(a,[.2,99.8]); a=np.clip((a.astype(np.float32)-lo)/max(hi-lo,50)*255,0,255).astype(np.uint8); q=cv2.resize(a,(168,168),interpolation=cv2.INTER_CUBIC)[...,::-1].copy(); t=f"{len(L)}"; cv2.putText(q,t,(3,13),0,.45,(0,0,0),3); cv2.putText(q,t,(3,13),0,.45,(0,255,255),1); C.append(cv2.copyMakeBorder(q,1,1,1,1,cv2.BORDER_CONSTANT)); L.append(f"{area}_{y}:{r.Index}")
n=10; open(sys.argv[1].replace(".jpg",".txt"),"w").write("\n".join(L))
while len(C)%n: C.append(np.zeros_like(C[0]))
cv2.imwrite(sys.argv[1],np.vstack([np.hstack(C[i:i+n]) for i in range(0,len(C),n)]),[1,85])
