"""painted46.py: painted remains behind one interface, whatever set they come from.
sets(): name -> description | meta(name) one line per painted thing (pid, pv, E, N, flight, file, kind, clothing, light, surface, true_area) | get(pid,pv,raw=False) window as dict(img, orig, valid, res, E0, N1, bands, y8), raw = bands as in the photo file
hits(name): spots of the infrared finder and of the colour finder in the painted windows (tables with pid, pv, hit) -> made by  painted46.py scan NAME SECONDS  (kept in work/pt_NAME_*.pkl)
pid = 1,000,000 x number of the set + id of the set"""
from base46 import *
import cv2; from meas46 import std; from fetch46 import enc,dec
BASE={"p25":1000000,"r46":2000000}
PH=R46+"paint/"
BAD46=(25,64,332,429)                                        # windows of the 2024/2026 set where the painted patch shows as a dark square (the ground of the whole patch was darkened): left out everywhere
def _r46(k):
    """tables of the painting helper: painted.csv, spots_ir.csv, spots_colour.csv; before he is finished the parts in out/"""
    n=dict(res="painted",ir="spots_ir",col="spots_colour")[k]
    if os.path.exists(PH+n+".csv"): return pd.read_csv(PH+n+".csv",low_memory=False)
    return pd.concat([pd.read_csv(f,low_memory=False) for f in sorted(glob.glob(PH+f"out/{k}_[0-9].csv"))],ignore_index=True)
def _lp46():
    import importlib.util as U; q=U.spec_from_file_location("lp46",PH+"load_painted.py"); m=U.module_from_spec(q); q.loader.exec_module(m); return m
_T=lambda s: s.astype(str).str.lower().eq("true")
def _p25():
    sys.path.insert(1,S+"/search/score/paint"); import load_painted as L; return L
_M={}
def meta(name):
    if name in _M: return _M[name]
    if name=="p25":
        P=pd.read_csv(S+"/search/score/paint/painted.csv",low_memory=False); P=P[~P.surface.isin(["water","unclear"])].copy(); P["file"]="nrgb"; P["year"]=2025
    if name=="r46":
        P=_r46("res"); P=P[~P.surface.astype(str).isin(["water","unclear"])&~P.id.isin(BAD46)].drop_duplicates(["id","v"],keep="last").copy(); P["file"]=np.where(P.typ=="24p","rgb","nrgb"); P["flight"]=P.flight.str.replace(":rgb",""); P["true_area"]=P.area; P["f_ir"]=_T(P.found_ir); P["f_col"]=_T(P.found_colour)
    P["pid"]=P.id+BASE[name]; P["pv"]=P.v; P["bands"]=np.where(P.file=="rgb","RGB",np.where(P.year==2026,"RGBN","NRGB")); _M[name]=P.reset_index(drop=True); return _M[name]
def get(pid,pv,raw=False):
    pid=int(pid); name=next(k for k,b in BASE.items() if b<=pid<b+1000000); i=pid-BASE[name]
    if name=="p25": d=_p25().get(i,pv); d=dict(img=d["img"],orig=d["orig"],valid=d["valid"],res=d["res"],E0=d["E0"],N1=d["N1"],cov=d["cov"],p5=d["p5"]); b="NRGB"
    if name=="r46":
        global _L46
        try: _L46
        except NameError: _L46=_lp46()
        d=_L46.get(i,pv); b=d["bands"]; d={k:d[k] for k in("img","orig","valid","res","E0","N1","cov")}
    if raw: return dict(d,bands=b)
    img=dec(enc(d["img"])); x,nb=std(img,b); return dict(d,img=x,bands=nb,y8=b=="RGBN")
def scan(name,lim,part=0,parts=1):
    """both finders on every painted window; hit = the spot touches the painted thing"""
    from softscan import softscan; from colscan import colscan,judge; t0=time.time(); P=meta(name); f=lambda k: f"{W}pt_{name}_{k}_{part}.pkl"; old={k:(pd.read_pickle(f(k)) if os.path.exists(f(k)) else pd.DataFrame()) for k in("ir","col","done")}; done=set(zip(old["done"].pid,old["done"].pv)) if len(old["done"]) else set(); I=[]; Cc=[]; Dn=[]; n=0
    for t in P.itertuples():
        if t.pid%parts!=part or (t.pid,t.pv) in done: continue
        if time.time()-t0>lim: break
        d=get(t.pid,t.pv,raw=True); foot=cv2.dilate((d["cov"]>.2).astype(np.uint8),np.ones((5,5),np.uint8))>0; b=d["bands"]
        def hit(T): a=((T.E.astype(float)-d["E0"])/d["res"]-.5).round().astype(int).clip(0,foot.shape[1]-1); q=((d["N1"]-T.N.astype(float))/d["res"]-.5).round().astype(int).clip(0,foot.shape[0]-1); return foot[q,a]
        if b!="RGB":
            x=d["img"] if b=="NRGB" else d["img"][...,[3,0,1,2]].astype(np.float32)*257.; T=softscan(dict(d,img=x),t.E-7,t.N-7,t.E+7,t.N+7,t.flight)
            if len(T): T["low5"]=T.nirabs<=d["p5"] if d.get("p5") is not None else False; I.append(T.assign(hit=hit(T),pid=t.pid,pv=t.pv))
        Q=colscan(d,b,t.E-7,t.N-7,t.E+7,t.N+7,t.flight)
        if len(Q):
            g,w=judge(Q,t.E-7,t.N-7,t.E+7,t.N+7)
            for q,k in ((g,1),(w,0)):
                if len(q): Cc.append(q.assign(good=k,hit=hit(q),pid=t.pid,pv=t.pv))
        Dn.append((t.pid,t.pv)); n+=1
    for k,A in (("ir",I),("col",Cc),("done",[pd.DataFrame(Dn,columns=["pid","pv"])])): pd.concat([old[k]]+A,ignore_index=True).to_pickle(f(k))
    print(name,part,"new",n,"left",int((P.pid%parts==part).sum())-len(done)-n,round(time.time()-t0),"s")
INNER={"p25":7.,"r46":10.}                                    # half size of the square searched in a painted window
def hits(name):
    """spots of both finders in the painted windows"""
    if name=="r46":
        I,Cc=_r46("ir"),_r46("col"); k=set(zip(meta(name).id,meta(name).pv)); f=lambda T: T[(T.v>=0)&np.array([a in k for a in zip(T.id,T.v)],bool)].copy(); I,Cc=f(I),f(Cc)
        for T in (I,Cc): T["pid"]=T.id+BASE[name]; T["pv"]=T.v; T["hit"]=_T(T.belongs_to_painted); T.drop(columns=["id","v","belongs_to_painted"],inplace=True)
        Cc["good"]=(Cc.grade=="good").astype(int); I["low5"]=_T(I.low5)
        return _clean(I,Cc)
    g=lambda k: pd.concat([pd.read_pickle(f) for f in sorted(glob.glob(f"{W}pt_{name}_{k}_[0-9].pkl"))],ignore_index=True); return _clean(g("ir"),g("col"))
def _clean(I,Cc): I=derive(num(I,IRC)); I["low5"]=I.low5.astype(str).eq("True"); I["hit"]=I.hit.astype(bool); I["A"]=on(I.E.values,I.N.values,0); I=I[I[["R","G"]].max(axis=1)>=.1].reset_index(drop=True); Cc=dercol(num(Cc[Cc.good==1].copy(),CC)).reset_index(drop=True); Cc["hit"]=Cc.hit.astype(bool); Cc["A"]=on(Cc.E.values,Cc.N.values,0); return I,Cc
if __name__=="__main__": scan(sys.argv[2],float(sys.argv[3]),int(sys.argv[4]) if len(sys.argv)>4 else 0,int(sys.argv[5]) if len(sys.argv)>5 else 1)
