"""clust2.py: groups of infrared-bright pieces that are NOT plant-coloured; ring counts all pieces. writes groups2.pkl"""
import pandas as pd,numpy as np,sys
from scipy.spatial import cKDTree
from scipy.stats import poisson
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
O="/data/glacier_work/search/score/colour/out/"; C="E N area length width nir_r top share NIR R G B ground pas z flight".split(); R=2.5
def groups(f,name,minr=1.38,maxa=4.):
    d=pd.read_csv(O+f,usecols=C,dtype={c:"float32" for c in C if c not in("E","N","flight")}); d=d[(d.nir_r>=minr)&(d.area<=maxa)]; out=[]; d["lr"]=np.log(np.maximum(d.R,.05)/np.maximum(d.G,.05)); d["lb"]=np.log(np.maximum(d.B,.05)/np.maximum(d.G,.05)); d["plant"]=(d.lb<-.06)&(d.lr<.06)
    for fl,q in d.groupby("flight",sort=False):
        X0=q[["E","N"]].to_numpy(); t0=cKDTree(X0); q=q[~q.plant]
        if len(q)<2: continue
        X=q[["E","N"]].to_numpy(); t=cKDTree(X); n25=t0.query_ball_point(X,25,return_length=True); n5=t0.query_ball_point(X,5,return_length=True); np0=t0.query_ball_point(X,R,return_length=True); nin=t.query_ball_point(X,R,return_length=True)
        pr=t.query_pairs(R,output_type="ndarray"); n=len(X); g=connected_components(coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(n,n)),directed=False)[1] if len(pr) else np.arange(n)
        q=q.assign(g=g,ring=n25-n5,nin=nin,nall=np0); k=q.groupby("g").size(); q=q[q.g.isin(k[k>=2].index)]; q["wa"]=q.area; s=q.groupby("g")
        a=s.agg(E=("E","mean"),N=("N","mean"),k=("E","size"),nin=("nin","max"),nall=("nall","max"),area=("area","sum"),amax=("area","max"),r=("nir_r","mean"),rmax=("top","max"),ring=("ring","median"),dE=("E",np.ptp),dN=("N",np.ptp),lr=("lr","mean"),lb=("lb","mean"),slr=("lr","std"),slb=("lb","std"),lrmax=("lr","max"),lbmax=("lb","max"),lrmin=("lr","min"),lbmin=("lb","min"),ground=("ground","median"),bright=("G","max"),pas=("pas","min")); a["flight"]=fl; out.append(a)
    a=pd.concat(out,ignore_index=True); a["list"]=name; a["exp"]=(a.ring+.5)/1885.*np.pi*R*R; a["sig"]=-poisson.logsf(a.nin-1,a.exp)/np.log(10); a["size"]=np.hypot(a.dE,a.dN); return a
if __name__=="__main__":
    G=pd.concat([groups("ns3_2025_ir.csv","25"),groups("ns3_2024i_ir.csv","24"),groups("ns3_2026_ir.csv","26")],ignore_index=True); G.to_pickle("groups2.pkl"); print(len(G),G.list.value_counts().to_dict())
    A=G[(abs(G.E-2642838.7)<4)&(abs(G.N-1109485)<4)]; print(A.to_string()); a=A.iloc[0]; print("rank by significance:",(G.sig>a.sig).sum()+1,"of",len(G))
    for t in (3,4,5,6,7,8,8.6): q=G[G.sig>=t]; print("sig>=",t,len(q),q.list.value_counts().to_dict(),"nin>=3:",(q.nin>=3).sum(),"area>=.15:",(q.area>=.15).sum(),"both:",((q.nin>=3)&(q.area>=.15)).sum())
