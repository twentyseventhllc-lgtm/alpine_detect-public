S="/data/glacier_work/search/score/colour/"
p=S+"colscan.py"; s=open(p).read()
s=s.replace("&(T.opp<=.8)&(T.ownc>=.35); k=","&(T.opp<=.8)&(T.ownc>=np.where(T.cls.isin([\"red\",\"pink\"]),.12,.30)); k=")
open(p,"w").write(s)
p=S+"t12_paint.py"; s=open(p).read()
s=s.replace('''    T=c.colscan(dict(img=y*255.,valid=d["valid"],res=r,E0=d["E0"],N1=d["N1"]),"RGB",e,n,e+200,n+200,fid)
    if len(T): g,w=c.judge(T,e-6,n-6,e+206,n+206); T=pd.concat([g.assign(good=1),w.assign(good=0)])
''','''    T=c.colscan(dict(img=y*255.,valid=d["valid"],res=r,E0=d["E0"],N1=d["N1"]),"RGB",e,n,e+200,n+200,fid); T0=c.colscan(d,n3.bands(fid,kind),e,n,e+200,n+200,fid)
    if len(T):                                                                     # alike things are counted among the real ones only, each piece is judged as if it were the only one
        a,b,op=c.alike(T); T["opp"]=op.round(2); T["ownc"]=c.own(T); q=[c.alike(pd.concat([T.iloc[[i]][["E","N","s","hue","area","length"]],T0[["E","N","s","hue","area","length"]]])) if len(T0) and any(np.hypot(T.E.iloc[i]-(d["E0"]+(p[0]+.5)*r),T.N.iloc[i]-(d["N1"]-(p[1]+.5)*r))<.7 for p in P) else None for i in range(len(T))]
        T["n15"]=[0 if z is None else z[0][0] for z in q]; T["ncell"]=[0 if z is None else z[1][0] for z in q]; T["good"]=c.keep(T).astype(int)
''').replace('"bright","n15","opp"','"bright","n15","ncell","opp"')
open(p,"w").write(s)
