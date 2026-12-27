"""paint_test.py [seconds]: the painted test set of the 10 cm network (make_test.py: same places, same kinds and clothing, same random numbers) once more on the 25 cm photos, sharpness, tone and noise of the photo -> test25/ID.png, ID_label.png, test25.csv; goes on after a stop"""
import os; os.environ.update(OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1")
import sys,time,zlib,json; sys.path.insert(0,"/data/glacier_work/search/stdphoto"); from style25 import *; import pandas as pd; cv2.setNumThreads(1); os.makedirs(O+"/test25",exist_ok=True); t0=time.time(); lim=float(sys.argv[1]) if len(sys.argv)>1 else 1e9
W=pd.read_csv(S+"/search/net/paint/test_windows.csv").sort_values("id").reset_index(drop=True); V=pd.read_csv(O+"/win.csv").drop_duplicates("id").set_index("id"); PAIR=[(k,c) for k in PN.REMAINS for c in PN.CLOTHES]; n=0
for y,g in W.groupby("year"):
    r0=np.random.default_rng(int(y)); L=[]
    while len(L)<3*len(g): L+=[PAIR[i] for i in r0.permutation(len(PAIR))]
    for j,(_,q) in enumerate(g.iterrows()):
        f=f"{O}/test25/{q.id}"
        if os.path.exists(f+".json") or q.id not in V.index or time.time()-t0>lim: continue
        v=V.loc[q.id]
        if v.valid<.98: continue
        a=cv2.imread(f"{O}/win/{q.id}.png")[...,::-1].copy(); rng=np.random.default_rng(zlib.crc32(q.id.encode())); PN.style(q.flight,rng); st=style25(int(v.year),np.random.default_rng(zlib.crc32(q.id.encode())+1)); new,th,lb=PN.paint_window(a,dict(flight=q.flight,E0=float(v.E0),N1=float(v.N1),res=.1),rng,3,2,year_style=st,kinds=L[3*j:3*j+3]); cv2.imwrite(f+".png",new[...,::-1],[cv2.IMWRITE_PNG_COMPRESSION,2]); cv2.imwrite(f+"_label.png",lb); json.dump([dict(id=q.id,n=k,flight=q.flight,fyear=int(y),year25=int(v.year),**{a_:(b_.item() if hasattr(b_,"item") else b_) for a_,b_ in t.items()}) for k,t in enumerate(th)],open(f+".json","w")); n+=1
import glob; R=[t for f in sorted(glob.glob(O+"/test25/*.json")) for t in json.load(open(f))]; D=pd.DataFrame(R); D.to_csv(O+"/test25.csv",index=False); r=D[D.what=="remains"]; print(n,"new windows;",D.id.nunique(),"windows",len(r),"remains",round(time.time()-t0),"s"); print(r.groupby("kind")[["area","extent","contrast","colour","z"]].median().round(2).to_string()); print("hardly visible",round(float(((r.contrast.abs()<.08)&(r.colour<.06)).mean()),3))
