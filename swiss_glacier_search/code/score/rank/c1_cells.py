"""c1_cells.py: cells of the search, missing cells, km2 of ice (zone A) and of the 60 m belt (zone B) that the 2025 pictures show"""
from things import *
import time; from icenow import OUT; import cv2; sys.path[:0]=[S+"/tools"]
import os; os.chdir(S); t0=time.time(); from nirsweep2 import jobs
C=jobs("2025"); D=[l.split() for l in open(S+"/search/out/nirsweep_2025.done") if l.strip()]; d={(int(a),int(b)):(f,float(k)) for a,b,f,k in D}; miss=[c for c in C if c not in d]; print("cells on glacier ground",len(C),"done",len(d),"missing",len(miss),"| done without a picture",sum(f=="none" or k<=0 for f,k in d.values()),"| km2 with a picture",round(sum(k for _,k in d.values()),1),round(time.time()-t0,1),"s")
z=np.load(OUT); M=z["M"].astype(np.uint8); G=cv2.dilate(M,np.ones((13,13),np.uint8)); E0,N1,R=float(z["E0"]),float(z["N1"]),float(z["R"]); A=B=0.; T0=0.
for (e,n),(f,k) in d.items():
    x=int((e-E0)/R); y=int((N1-(n+200))/R); m=M[y:y+20,x:x+20].mean(); g=G[y:y+20,x:x+20].mean(); A+=k*m; B+=k*(g-m); T0+=k
print("km2 of ice (zone A) seen",round(A,1),"| belt of 60 m (zone B)",round(B,1),"| the rest",round(T0-A-B,1),"| all ice of the map km2",round(M.sum()*1e-4,1)); by=pd.Series([f for f,k in d.values()]).value_counts(); print("flights used",len(by)-("none" in by.index))
