"""onfast.py: same answer as icenow.on(E,N,6) (today's ice and up to 60 m beside it), but the widened map is made once, kept on disk without compression and shared by all processes"""
import os,numpy as np,sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search"]; import icenow
F=S+"/search/fast/on6.npy"; _z=np.load(icenow.OUT); _g=(float(_z["E0"]),float(_z["N1"]),float(_z["R"]))
if not os.path.exists(F):
    import cv2; m=cv2.dilate(_z["M"].astype(np.uint8),np.ones((13,13),np.uint8))>0; np.save(F[:-4]+f".{os.getpid()}.npy",m); os.replace(F[:-4]+f".{os.getpid()}.npy",F)
_M=np.load(F,mmap_mode="r")
def on(E,N,grow=6):
    assert grow==6; x=((np.asarray(E)-_g[0])/_g[2]).astype(int); y=((_g[1]-np.asarray(N))/_g[2]).astype(int); k=(x>=0)&(y>=0)&(x<_M.shape[1])&(y<_M.shape[0]); o=np.zeros(len(x),bool); o[k]=_M[y[k],x[k]]; return o
if __name__=="__main__":
    import time,pandas as pd; r=np.random.default_rng(1); T=pd.read_csv(S+"/search/score/colour/out/ns3_2024i_ir.csv",usecols=["E","N"]).sample(200000,random_state=1); e=np.r_[r.uniform(2480000,2840000,2000000),T.E.values,T.E.values+r.normal(0,80,len(T))]; n=np.r_[r.uniform(1070000,1300000,2000000),T.N.values,T.N.values+r.normal(0,80,len(T))]
    t=time.process_time(); a=icenow.on(e,n,6); t1=time.process_time(); b=on(e,n,6); t2=time.process_time(); print("points",len(e),"on ice",int(a.sum()),"different answers:",int((a!=b).sum()),"map",_M.shape,"| old %.2f s, new %.2f s"%(t1-t,t2-t1))
