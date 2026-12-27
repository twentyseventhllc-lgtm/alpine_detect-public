import sys,os; p=sys.argv[1]; os.environ["PART"]=p; sys.argv=["x"]; sys.path.insert(0,"/data/glacier_work/search/r25/check"); from lib46 import *; import autoget as ag; from concurrent.futures import ThreadPoolExecutor
K=pd.read_csv(S+"/search/r25/check_key_private.csv"); K=K[(K.part==int(p))&(K.test==1)]; Q=pd.read_csv(C+"real_flagged.csv").set_index("k",drop=False); Q=Q.loc[K.k.tolist()]; J=ag.jobs(Q); e=0
def f(j):
    try: ag.small(j[0],j[1],j[2],j[3],conns=1); return 1
    except Exception as x: return repr(x)[:80]
with ThreadPoolExecutor(5) as P: r=list(P.map(f,[(j[1],j[2],round(float(Q.E[j[0]]),2),round(float(Q.N[j[0]]),2)) for j in J]))
print("part",p,"test things",len(Q),"windows",len(J),"ok",sum(x==1 for x in r),[x for x in r if x!=1][:3])
