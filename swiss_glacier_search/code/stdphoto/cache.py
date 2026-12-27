"""cache.py: keeps every byte range that was read from the photo files in a local store (sqlite), so that the same cells can be read again exactly as the search reads them, without the network.  use(FILE) switches it on for fastread / std.read"""
import sqlite3,threading,time,sys; S="/data/glacier_work"; sys.path.insert(0,S+"/search"); import fastread
_L=threading.local(); _RAW=fastread.rng; F=None; LK=threading.Lock(); ST=dict(hit=0,miss=0,bytes=0)
def con():
    if getattr(_L,"f",None)!=F: _L.c=sqlite3.connect(F,timeout=120,isolation_level=None); _L.c.execute("pragma journal_mode=wal"); _L.c.execute("pragma synchronous=off"); _L.c.execute("create table if not exists r(k text primary key, b blob)"); _L.f=F
    return _L.c
def rng(u,a,n,tries=6):
    k=f"{u.rsplit('/',1)[1]}|{a}|{n}"; r=con().execute("select b from r where k=?",(k,)).fetchone()
    if r: ST["hit"]+=1; return r[0]
    b=_RAW(u,a,n,tries); ST["miss"]+=1; ST["bytes"]+=len(b)
    with LK:
        for t in range(20):
            try: con().execute("insert or ignore into r values(?,?)",(k,b)); break
            except sqlite3.OperationalError: time.sleep(.3)
    return b
_init=fastread.Remote.__init__
def rinit(s,u):
    """length of the file: kept too"""
    k=f"{u.rsplit('/',1)[1]}|len"; r=con().execute("select b from r where k=?",(k,)).fetchone(); import io; s.u=u; s.p=0; s.c={}
    if r: s.n=int(r[0])
    else:
        for t in range(6):
            try: s.n=int(fastread.ses().head(u,timeout=60,allow_redirects=True).headers["Content-Length"]); break
            except Exception as x:
                if t==5: raise
                time.sleep(.6*2**t)
        with LK: con().execute("insert or ignore into r values(?,?)",(k,str(s.n).encode()))
def use(f):
    global F; F=f; fastread.rng=rng; fastread.Remote.__init__=rinit
