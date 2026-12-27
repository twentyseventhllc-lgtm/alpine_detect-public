"""clust.py: isolated groups of infrared-bright pieces in the stored softscan lists (like the find on the Trift glacier above Saas-Grund, 6 Sep 2025).
for every piece: n_in = pieces within R m, ring = pieces 5-25 m away -> Poisson; groups = linked pieces (< R m)."""
import pandas as pd,numpy as np,sys
from scipy.spatial import cKDTree
from scipy.stats import poisson
from scipy.sparse.csgraph import connected_components
from scipy.sparse import coo_matrix
O="/data/glacier_work/search/score/colour/out/"; C="E N area length width nir_r top share NIR R G B ground pas z flight".split(); R=2.5
def groups(f,name,minr=1.38):
    d=pd.read_csv(O+f,usecols=C,dtype={c:"float32" for c in C if c not in("E","N","flight")}); d=d[(d.nir_r>=minr)&(d.area<=4)]; out=[]
    for fl,q in d.groupby("flight",sort=False):
        X=q[["E","N"]].to_numpy(); t=cKDTree(X); n25=t.query_ball_point(X,25,return_length=True); n5=t.query_ball_point(X,5,return_length=True); nin=t.query_ball_point(X,R,return_length=True)
        pr=t.query_pairs(R,output_type="ndarray"); n=len(X); g=connected_components(coo_matrix((np.ones(len(pr)),(pr[:,0],pr[:,1])),shape=(n,n)),directed=False)[1] if len(pr) else np.arange(n)
        q=q.assign(g=g,ring=n25-n5,nin=nin); s=q.groupby("g"); k=s.size(); keep=k[k>=2].index
        q=q[q.g.isin(keep)]; q["lr"]=np.log(np.maximum(q.R,.05)/np.maximum(q.G,.05)); q["lb"]=np.log(np.maximum(q.B,.05)/np.maximum(q.G,.05)); s=q.groupby("g")
        a=s.agg(E=("E","mean"),N=("N","mean"),k=("E","size"),nin=("nin","max"),area=("area","sum"),amax=("area","max"),r=("nir_r","mean"),rmax=("top","max"),ring=("ring","median"),dE=("E",np.ptp),dN=("N",np.ptp),lr=("lr","mean"),lb=("lb","mean"),slr=("lr","std"),slb=("lb","std"),lrmax=("lr","max"),lbmax=("lb","max"),ground=("ground","median"),bright=("G","max"),pas=("pas","min")); a["flight"]=fl; out.append(a)
    a=pd.concat(out,ignore_index=True); a["list"]=name; lam=(a.ring+.5)/1885.; a["exp"]=lam*np.pi*R*R; a["sig"]=-poisson.logsf(a.nin-1,a.exp)/np.log(10); a["size"]=np.hypot(a.dE,a.dN); return a
if __name__=="__main__":
    G=pd.concat([groups("ns3_2025_ir.csv","25"),groups("ns3_2024i_ir.csv","24"),groups("ns3_2026_ir.csv","26")],ignore_index=True); G.to_pickle("groups.pkl"); print(len(G),G.list.value_counts().to_dict())
    A=G[(abs(G.E-2642838.7)<4)&(abs(G.N-1109485)<4)]; print(A.to_string())
    for k in (2,3,4,5): print("groups with nin>=",k,(G.nin>=k).sum(),"with ring<=3:",((G.nin>=k)&(G.ring<=3)).sum(),"ring<=1:",((G.nin>=k)&(G.ring<=1)).sum())
    a=A.iloc[0]; print("rank of the find by significance:",(G.sig>a.sig).sum()+1,"of",len(G)); print("not green:",((G.sig>=a.sig)&((G.lrmax>-.1)|(G.lbmax>-.0))).sum())
