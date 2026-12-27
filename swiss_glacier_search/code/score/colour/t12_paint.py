"""t12_paint.py: cloth of many colours painted into the kept pictures: which share does the colour finder report? Flat pieces, colours as a camera shows them in full sun (values 0..1 of the picture file), dimmed with the light of the place, blurred like the photo"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,pandas as pd,cv2,time; import t07_sample as t7, nirsweep3 as n3; import colscan as c
O=S+"/search/score/colour/out/"
COL={"red":(.70,.16,.16),"red, faded":(.62,.32,.32),"red, dark":(.36,.12,.12),"pink":(.80,.40,.55),"orange":(.85,.42,.12),"orange, faded":(.74,.50,.34),"yellow":(.85,.74,.15),"yellow, faded":(.74,.69,.42),"green":(.12,.45,.22),"olive":(.36,.38,.22),"turquoise":(.12,.58,.58),"blue":(.12,.25,.65),"blue, dark":(.10,.14,.30),"blue, faded (jeans)":(.36,.45,.60),"violet":(.40,.20,.55)}
SIZE={"0.3 x 0.3":(.3,.3),"0.4 x 0.6":(.4,.6),"0.6 x 1.1":(.6,1.1)}
def paint(x,v,r,rng,n,jpeg,ok):
    H,W=x.shape[:2]; P=[]; y=x.mean(2); names=list(COL); sizes=list(SIZE); tries=0; M=np.zeros((H,W),np.float32); C=np.zeros_like(x)
    while len(P)<n and tries<n*60:
        tries+=1; X,Y=rng.uniform(70,W-70),rng.uniform(70,H-70)
        if not v[int(Y)-20:int(Y)+20,int(X)-20:int(X)+20].all() or not ok(X,Y) or any(np.hypot(X-p[0],Y-p[1])<80 for p in P): continue
        lo=y[int(Y)-50:int(Y)+50,int(X)-50:int(X)+50]; light=min(1.,np.percentile(lo,75)/.45); here=float(np.median(y[int(Y)-4:int(Y)+5,int(X)-4:int(X)+5])); nm=names[rng.integers(len(names))]; sz=sizes[rng.integers(len(sizes))]; a,b=SIZE[sz]; th=rng.uniform(0,180); sh=rng.uniform(.8,1.1)
        box=cv2.boxPoints(((X*4,Y*4),(b/r*4,a/r*4),th)); x0,y0=int(X)-12,int(Y)-12; q=np.zeros((96,96),np.float32); cv2.fillPoly(q,[np.round(box-[x0*4,y0*4]).astype(np.int32)],1.); q=q.reshape(24,4,24,4).mean((1,3)); M[y0:y0+24,x0:x0+24]=np.maximum(M[y0:y0+24,x0:x0+24],q); C[y0:y0+24,x0:x0+24]=np.array(COL[nm])*light*sh; P.append((X,Y,nm,sz,here/max(np.percentile(lo,75),.01),light))
    M=cv2.GaussianBlur(M,(0,0),.55); out=x.copy(); k=M>.002; out[k]=(1-M[k,None])*x[k]+M[k,None]*C[k]
    if jpeg:                                                                       # colour at half resolution, as in the picture files
        u=(np.clip(out,0,1)*255).astype(np.uint8); u=cv2.imdecode(cv2.imencode(".jpg",u[...,::-1],[cv2.IMWRITE_JPEG_QUALITY,90])[1],1)[...,::-1]; kk=cv2.dilate(k.astype(np.uint8),np.ones((9,9),np.uint8))>0; out[kk]=u[kk]/255.
    return out,P
def one(a):
    tag,e,n,fl,seed=a; kind="rgb" if ":rgb" in fl else "nrgb"; fid=fl.replace(":rgb",""); d=t7.cached(n3.K[fid][kind],e-6.,n-6.,e+206.,n+206.); r=d["res"]; rng=np.random.default_rng(seed); x=c.to_rgb(d["img"],n3.bands(fid,kind)); import icenow
    if not hasattr(one,"M"): z=np.load(icenow.OUT); one.M=z["M"]; one.g=(float(z["E0"]),float(z["N1"]),float(z["R"]))
    ok=lambda X,Y: one.M[int((one.g[1]-(d["N1"]-Y*r))/one.g[2]),int((d["E0"]+X*r-one.g[0])/one.g[2])]
    y,P=paint(x,d["valid"],r,rng,60,kind=="rgb",ok)
    if not P: return pd.DataFrame()
    T=c.colscan(dict(img=y*255.,valid=d["valid"],res=r,E0=d["E0"],N1=d["N1"]),"RGB",e,n,e+200,n+200,fid); T0=c.colscan(d,n3.bands(fid,kind),e,n,e+200,n+200,fid)
    if len(T):                                                                     # alike things are counted among the real ones only, each piece is judged as if it were the only one
        a,b,op=c.alike(T); T["opp"]=op.round(2); T["ownc"]=c.own(T); q=[c.alike(pd.concat([T.iloc[[i]][["E","N","s","hue","area","length"]],T0[["E","N","s","hue","area","length"]]])) if len(T0) and any(np.hypot(T.E.iloc[i]-(d["E0"]+(p[0]+.5)*r),T.N.iloc[i]-(d["N1"]-(p[1]+.5)*r))<.7 for p in P) else None for i in range(len(T))]
        T["n15"]=[0 if z is None else z[0][0] for z in q]; T["ncell"]=[0 if z is None else z[1][0] for z in q]; T["good"]=c.keep(T).astype(int)
    R=[]
    for X,Y,nm,sz,rel,li in P:
        E,N=d["E0"]+(X+.5)*r,d["N1"]-(Y+.5)*r; q=T[np.hypot(T.E-E,T.N-N)<.7].sort_values("s",ascending=False) if len(T) else T; o=dict(tag=tag,cell=f"{e}_{n}",col=nm,size=sz,rel=rel,light=li,found=int(len(q)>0 and q.good.max()),seen=int(len(q)>0))
        if len(q): b=q.iloc[0]; o.update({k:b[k] for k in ("s","z","hue","cls","net","R","G","B","bright","n15","ncell","opp","ownc","area","own_r","own_g","own_b","NIR")})
        R.append(o)
    return pd.DataFrame(R)
def table(R):
    print(len(R),"pieces, found",round(R.found.mean(),2),"| seen but judged weak",round((R.seen-R.found).mean(),2)); print(R.pivot_table(index="col",columns="size",values="found",aggfunc="mean").round(2).assign(all=R.groupby("col").found.mean().round(2),seen=R.groupby("col").seen.mean().round(2),s=R.groupby("col").s.median().round(2),z=R.groupby("col").z.median().round(1),hue=R.groupby("col").hue.median(),bright=R.groupby("col").bright.median().round(2),B=R.groupby("col").B.median().round(2),ownc=R.groupby("col").ownc.median().round(2)).reindex(COL).to_string()); print("by file kind",R.groupby("tag").found.mean().round(2).to_dict())
if __name__=="__main__":
    from concurrent.futures import ProcessPoolExecutor
    J=[]
    for t in sys.argv[1:]: D=pd.read_csv(O+f"smp_{t}_cells.csv"); D=D[(D.part=="colour")&(D.km>.02)]; J+=[(t,int(a),int(b),f,i) for i,(a,b,f) in enumerate(zip(D.e,D.n,D.flight))]
    with ProcessPoolExecutor(2) as p: R=pd.concat(p.map(one,J))
    R.to_csv(O+"painted.csv",index=False); pd.set_option("display.width",220); table(R)
