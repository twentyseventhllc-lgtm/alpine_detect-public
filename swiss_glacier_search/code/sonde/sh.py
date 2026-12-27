"""sh.py: summaries (first, highest, last received position) of all sondes of chosen launch places from the public SondeHub archive"""
import os,sys,json,re,time,threading,datetime as dt; sys.dont_write_bytecode=True; D="/data/glacier_work/search/sonde"; os.environ["REQUESTS_CA_BUNDLE"]="/root/.ccr/ca-bundle.crt"
import requests; from concurrent.futures import ThreadPoolExecutor; from urllib.parse import quote; from xml.etree import ElementTree as X
L=threading.local(); B="https://history.sondehub.org/"; NS="{http://s3.amazonaws.com/doc/2006-03-01/}"
def ses():
    if not hasattr(L,"s"): L.s=requests.Session()
    return L.s
def get(u,tries=5):
    for t in range(tries):
        try:
            r=ses().get(u,timeout=40)
            if r.status_code==200: return r.content
            if r.status_code==404: return None
        except requests.RequestException: pass
        time.sleep(.5*2**t)
    return None
def ls(prefix,delim=None):
    K=[]; P=[]; tok=None
    while True:
        b=get(B+"?list-type=2&max-keys=1000&prefix="+quote(prefix,safe="")+("&delimiter="+delim if delim else "")+("&continuation-token="+quote(tok,safe="") if tok else "")); x=X.fromstring(b); K+=[e.find(NS+"Key").text for e in x.iter(NS+"Contents")]; P+=[e.find(NS+"Prefix").text for e in x.iter(NS+"CommonPrefixes")]; n=x.find(NS+"NextContinuationToken")
        if n is None: return K,P
        tok=n.text
def summaries(site,a,b):
    """all flights of a launch place, months a..b as 'YYYY/MM'"""
    f=f"{D}/site_{site}_{a}_{b}.json".replace("/","-").replace(D.replace("/","-")+"-",D+"/")
    if os.path.exists(f): return json.load(open(f))
    y,m=map(int,a.split("/")); M=[]
    while f"{y}/{m:02d}"<=b: M.append(f"{y}/{m:02d}"); y,m=(y,m+1) if m<12 else (y+1,1)
    with ThreadPoolExecutor(16) as p: K=[k for r in p.map(lambda q: ls(f"launchsites/{site}/{q}/")[0],M) for k in r]; R=[(k,json.loads(z)) for k,z in zip(K,p.map(lambda k:get(B+k),K)) if z]
    json.dump(R,open(f,"w")); return R
if __name__=="__main__":
    t=time.time(); print(get(B+"robots.txt")); K,P=ls("launchsites/","/"); s=[p.split("/")[1] for p in P]; print(len(s),"launch places; around Switzerland:",[x for x in s if re.match(r"^(06|07|10|11|16)\d{3}$",x)],[x for x in s if not re.match(r"^\d{5}$",x)][:60]); R=summaries("06610","2023/08","2024/08"); print(len(R),"summaries",round(time.time()-t),"s"); print(json.dumps(R[0],indent=0)[:2600])
