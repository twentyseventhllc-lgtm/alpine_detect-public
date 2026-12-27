"""km2.py: how much of today's ice (zone A) and of the 60 m belt beside it (zone B) was looked at, by run: finished cells (*.done: E N flight km2 with a picture) x share of the 200 m cell in the zone"""
from base46 import *
import cv2, icenow
z=np.load(icenow.OUT); M=z["M"].astype(np.uint8); X0,Y1,R=float(z["E0"]),float(z["N1"]),float(z["R"]); M6=cv2.dilate(M,np.ones((13,13),np.uint8))
def share(e,n):
    a=np.s_[int((Y1-n-200)/R):int((Y1-n)/R),int((e-X0)/R):int((e+200-X0)/R)]; A=float((M[a]>0).mean()); return A,float((M6[a]>0).mean())-A
def table(tag):
    L=[l.split() for l in open(OUT+tag+".done")]; D=pd.DataFrame([(int(a[0]),int(a[1]),a[2],float(a[3])) for a in L if len(a)>=4],columns=["E","N","flight","km2"]).drop_duplicates(["E","N"],keep="last"); s=np.array([share(e,n) for e,n in zip(D.E,D.N)]); D["A"]=s[:,0]*D.km2; D["B"]=s[:,1]*D.km2; return D
if __name__=="__main__":
    for t in ("ns3_2026_ir","ns3_2026_colour","ns3_2024i_ir","ns3_2024i_colour","ns3_2024_colour"):
        D=table(t); D["rgb"]=D.flight.str.endswith(":rgb"); print(t,"cells",len(D),"with picture",int((D.km2>0).sum()),"km2",round(D.km2.sum(),1),"| ice",round(D.A.sum(),1),"belt",round(D.B.sum(),1),"| of it plain picture: ice",round(D[D.rgb].A.sum(),1),"belt",round(D[D.rgb].B.sum(),1))
    print("today's ice in all",round((M>0).sum()*R*R/1e6,1),"km2, belt",round(((M6>0).sum()-(M>0).sum())*R*R/1e6,1))
