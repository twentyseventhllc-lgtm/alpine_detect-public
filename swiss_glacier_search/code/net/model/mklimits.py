"""mklimits.py NAME: review limits for each year from the false things on the test cells (out/m_NAME_cells*.csv): number of the network that is passed by 2, 5, 10, 25 (= low) and 50 things per km2.
A straight line is fitted for each year through number against logarithm of the rate (places between 1.5 and 60 per km2), because a year has only about 2 km2 of test cells; -> limits.json: {"2018": {"r2":..,"r5":..,"r10":..,"low":..,"review":.. (= r5),"km2":..,"seen_5":.. (things per km2 really counted above r5)}, ..., "all": ...}"""
import sys,json,numpy as np,pandas as pd,os; ME=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,ME); from measure import loadcells
name=sys.argv[1]; A,K=loadcells(name); O={}
def fit(z,km):
    z=np.sort(z)[::-1]; r=np.arange(1,len(z)+1)/km; k=(r>=1.5)&(r<=60)&(z>-20); x=np.log(r[k]); w=np.sqrt(1/np.maximum(r[k],1e-3)); w/=w.sum(); mx,mz=(w*x).sum(),(w*z[k]).sum(); b=(w*(x-mx)*(z[k]-mz)).sum()/(w*(x-mx)**2).sum(); res=z[k]-(mz+b*(x-mx)); return lambda q: float(mz+b*(np.log(q)-mx)),float(np.std(res))
for y in ["all"]+sorted(K.year.unique().tolist()):
    a=A if y=="all" else A[A.year==y]; km=float((K if y=="all" else K[K.year==y]).km2.sum()); f,e=fit(a.z.values,km); q={f"r{r}":round(f(r),2) for r in (2,5,10,50)}; q["low"]=round(f(25),2); q["review"]=q["r5"]; q["km2"]=round(km,2); [q.__setitem__(f"seen_{r}",round(float((a.z>=q[f"r{r}"]).sum()/km),1)) for r in (2,5,10)]; q["seen_low"]=round(float((a.z>=q["low"]).sum()/km),1); O[str(y)]=q; print(y,q,"scatter of the fit",round(e,2))
O["net"]=name; json.dump(O,open(ME+"/limits.json","w"),indent=1)
