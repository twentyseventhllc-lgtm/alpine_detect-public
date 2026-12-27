"""sweep5.py (= sweep4.py, ice map kept in memory by onfast.py, same results): sweep4.py YEAR ... (same words as nirsweep3.py): nirsweep3 with the softer infrared finder softscan.py; writes the same files ns3_YEAR_ir.csv / ns3_YEAR_colour.csv in score/colour/out"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/soft",S+"/search/score/colour",S+"/search",S+"/tools"]; sys.dont_write_bytecode=True
import numpy as np, nirsweep3; from softscan import softscan; sys.path.insert(0,S+"/search/fast"); from onfast import on
GAIN={"RGBN":257.}                                   # 8 bit files (2026) to the scale of the 16 bit files
def infra(d,b,fid,e,n):
    if b=="RGBN": d=dict(d,img=d["img"][...,[3,0,1,2]].astype(np.float32)*GAIN[b])
    T=softscan(d,e,n,e+200,n+200,fid)
    if len(T): T=T[on(T.E.values.astype(float),T.N.values.astype(float),6)&(T[["R","G"]].astype(float).max(axis=1)>=.1)].reset_index(drop=True)       # only on today's ice and up to 60 m beside it; not where the visible bands are cut off at black
    if len(T):
        for c in ("nir_r","top","share","NIR","R","G","B","bgq","ground","z"): T[c]=T[c].astype(float).round(3)
        T["nirabs"]=T.nirabs.round(0)
    return T
nirsweep3.infra=infra
if __name__=="__main__": nirsweep3.main()
