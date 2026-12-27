"""t17_known_run.py: the known things through the whole program (nirsweep3.py itself, in the cells where they lie)"""
import sys,subprocess,os; S="/data/glacier_work"; ME=S+"/search/score/colour"; sys.path[:0]=[ME]
import numpy as np,pandas as pd
P={"Breithorn A":(2624976.95,1089825.3,"2025"),"Breithorn C1":(2625053.0,1089902.3,"2025"),"Breithorn C3":(2625033.5,1089879.6,"2025"),"red 22 Aug 2024":(2656000.07,1159405.15,"2024"),"red 16 Jul 2022":(2672879.95,1159541.07,"2022"),"orange 6 Sep 2025":(2622499.1,1089798.6,"2025"),"red 18 Sep 2025":(2654826.5,1155271.9,"2025"),"two red 19 Sep 2025":(2631458.6,1095602.6,"2025"),"living party 6 Sep 2025":(2622600.2,1090003.6,"2025")}
RUN=[("2025","both","nrgb","kn25"),("2025","both","nrgb","kn25sep19"),("2025","colour","rgb","kn25rgb"),("2024","both","nrgb","kn24"),("2022","colour","rgb","kn22")]
if len(sys.argv)>1:
    for y,m,f,t in RUN:
        c=ME+f"/out/cells_{t}.csv"; q={(int((e+d)//200*200),int(n//200*200)) for e,n,yy in P.values() if yy==y for d in (-3,3)}; pd.DataFrame(sorted(q),columns=["e","n"]).to_csv(c,index=False)
        for w in ("ir","colour","colour_weak"):
            for x in ("csv","done"):
                g=ME+f"/out/{t}_{w}.{x}"
                if os.path.exists(g): os.remove(g)
        r=subprocess.run([S+"/venv/bin/python","-W","ignore",ME+"/nirsweep3.py",y,"2","3",m,"first="+f,"tag="+t,"cells="+c]+(["only=2025-09-19"] if t.endswith("sep19") else []),capture_output=True,text=True); print(r.stdout.strip().split("\n")[-1],r.stderr[-300:],flush=True)
for y,m,f,t in RUN:
    for w in ("colour","ir"):
        g=ME+f"/out/{t}_{w}.csv"
        if not os.path.exists(g): continue
        T=pd.read_csv(g); print("==",t,w,len(T),"spots; cells",[l.split() for l in open(g.replace(".csv",".done"))])
        for n,(e,nn,yy) in P.items():
            if yy!=y or (t.endswith("sep19") and "19 Sep" not in n): continue
            q=T[np.hypot(T.E-e,T.N-nn)<3]; print("  %-24s"%n,"FOUND" if len(q) else "MISSED",len(q),(f"s {q.s.tolist()} z {q.z.tolist()} class {q.cls.tolist()} area {q.area.tolist()} flight {q.flight.iloc[0]}" if w=="colour" else f"nir_r {q.nir_r.round(2).tolist()} area {q.area.tolist()}") if len(q) else "")
