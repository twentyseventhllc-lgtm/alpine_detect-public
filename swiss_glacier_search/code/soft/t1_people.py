"""t1_people.py PART: softscan on the 31 cells with real people on ice, snow, debris; keeps the pictures in cells/"""
import sys,os,json,time; S="/data/glacier_work"; sys.path[:0]=[S+"/search/soft",S+"/search"]; sys.dont_write_bytecode=True
from softscan import *; import fastread; from icenow import on
O=S+"/search/soft/"; K={k["id"]:k for k in json.load(open(S+"/search/kry_all.json"))}; m=pd.read_csv(S+"/search/score/people/people.csv"); m=m[(m.kind=="person")&(m.surface!="rock beside ice")].copy(); m["ce"]=(m.E//200*200).astype(int); m["cn"]=(m.N//200*200).astype(int); part=int(sys.argv[1]); t0=time.time(); A=[]
for j,((fid,e,n),q) in enumerate(m.groupby(["flight","ce","cn"])):
    if j%2!=part: continue
    f=O+f"cells/{fid}_{e}_{n}.npz"
    if not os.path.exists(f): d=fastread.read(K[fid]["nrgb"],e-6,n-6,e+206,n+206,conns=4); np.savez(f,img=d["img"],valid=d["valid"],res=d["res"],E0=d["E0"],N1=d["N1"])
    z=np.load(f); d=dict(img=z["img"],valid=z["valid"],res=float(z["res"]),E0=float(z["E0"]),N1=float(z["N1"])); t=time.time(); T=softscan(d,e,n,e+200,n+200,fid); T["dt"]=time.time()-t; T["cell"]=f"{fid} {e} {n}"; A.append(T)
pd.concat(A).to_pickle(O+f"t1_{part}.pkl"); print(part,len(A),"cells",round(time.time()-t0),"s; scan",round(np.mean([T.dt.iloc[0] for T in A if len(T)]),2),"s per cell")
