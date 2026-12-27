"""open_all.py: one table of all still unexplained real things of every search (no painted tests) -> order/open_all.csv"""
import pandas as pd,numpy as np; S="/data/glacier_work/search/"; R=[]
def add(E,N,when,pr,pg,src,note): R.append(dict(E=round(float(E),1),N=round(float(N),1),when=str(when),p_remains=float(pr or 0),p_gear=float(pg or 0),src=src,note=str(note)[:160]))
c=pd.read_csv(S+"r25/compared.csv"); c=c[(c.test==0)&(c.verdict=="open")]; [add(r.E,r.N,r.flight[4:14],r.p_remains,r.p_gear,"2025 strict",f"{r['size']} {r.why}") for _,r in c.iterrows()]
v=pd.read_csv(S+"r46/check/verdicts.csv"); v=v[v.verdict.astype(str).str.contains("open")]; print("r46",len(v)); [add(r.E,r.N,str(r.flight)[:10],r.p_remains,r.p_clothing_gear,"2024/26 strict",f"{r['size']} {r.reviewer_reason}") for _,r in v.iterrows()]
for A,P in (("A1",(1,2,3)),("A2",(1,2))):
    K=pd.read_csv(S+f"net/strict/key_strict_{A}.csv")
    for p in P:
        V=pd.read_csv(S+f"net/strict/{A}_{p}/verdicts.csv"); m=K[(K.part==p)&(K.test==0)].merge(V,on="k",how="inner"); m["pr"]=pd.to_numeric(m.p_remains,errors="coerce").fillna(0); m["pg"]=pd.to_numeric(m.p_gear,errors="coerce").fillna(0); m=m[(m.verdict.astype(str)=="open")&(m.pr>=.03)]; print(A,p,len(m)); [add(r.E,r.N,r.flight[4:14],r.pr,r.pg,f"plain strict {A}",f"{r['size']} {r.why}") for _,r in m.iterrows()]
for t in ("R6","R7","R8"):
    f=pd.read_csv(S+f"stdphoto/rev/final_{t}.csv"); f=f[(f["class"]!="living_person")&(f.p_remains>=.02)]; print(t,len(f)); [add(r.E,r.N,r.photo,r.p_remains,r.p_gear,"25 cm "+t,f"{r.size_m} m {r.note}") for _,r in f.iterrows()]
H="""2608250.3,1095670.1,2023,.04,.4,crimson .7 x .35 m Glacier du Mont Mine
2614305.5,1093874.6,2023,.03,.3,small coloured
2596615.4,1095897.0,2023,.03,.3,small coloured
2637763.9,1094284.1,2023,.03,.3,small coloured
2637579.7,1094172.9,2023,.03,.3,small coloured
2618210.6,1090763.9,2023,.03,.3,small coloured
2603250.7,1091059.0,2023,.03,.3,small coloured
2631151.8,1087253.5,2023,.03,.3,small coloured
2631010.2,1087542.6,2023,.03,.3,small coloured
2591133.7,1087169.3,2023,.03,.3,small coloured
2632342.5,1086955.0,2023,.02,.05,dark person-sized bar
2628569.0,1087298.2,2023,.02,.05,dark person-sized bar
2623591.8,1087474.6,2023,.02,.05,dark person-sized bar
2626313.8,1086630.1,2023,.02,.05,dark person-sized bar
2630064.6,1086102.2,2023,.02,.05,dark person-sized bar
2632023.8,1087611.1,2023,.02,.05,dark person-sized bar
2624637.5,1087769.5,2023,.02,.05,dark person-sized bar
2622266.0,1088835.1,2023,.02,.05,small"""
for l in H.splitlines():
    a=l.split(",",5); add(a[0],a[1],a[2],a[3],a[4],"25 cm R1-R5",a[5])
X="""2650145,1159220,2025-09-18,.05,.22,RED OBJECT Obers Ischmeer (expected place in August 2027; Sept 2025 at 2650162.8/1159163.6)
2618143.4,1091732.6,2023-08-22,.12,.61,Matterhorn M1 red .85 x .8 m + light-blue patch
2617801.6,1091769.4,2023-08-22,.08,.60,Matterhorn M4
2617449.7,1093186.8,2023-08-22,.07,.28,Matterhorn M2
2671100.6,1164388.3,2024-08-23,.12,.16,Alpligletscher group of odd colours
2621454.3,1108622.2,2022-07,.05,.2,Brunegg flat red cloth or foil
2696600.8,1160570.2,2023,.04,.3,Maighels royal-blue .5 x .9 m
2652944.4,1153155.8,2023,.01,.05,Studer dot (balloon parachute most likely)
2642871.1,1111515.2,2024-08-23,.07,.03,Lagginhorn lying person
2624977.0,1089825.3,2025-09-06,.1,.5,Breithorn red pieces (largest)
2633139.1,1089388.3,2023,.03,.05,Monte Rosa rock"""
for l in X.splitlines():
    a=l.split(",",5); add(a[0],a[1],a[2],a[3],a[4],"special",a[5])
d=pd.DataFrame(R); d=d.sort_values("p_remains",ascending=False); keep=[]
for _,r in d.iterrows():
    if not any(np.hypot(r.E-k.E,r.N-k.N)<3 for k in keep): keep.append(r)
d=pd.DataFrame(keep).reset_index(drop=True); d.to_csv(S+"lubis/order/open_all.csv",index=False); print(len(d)); print(d.groupby("src").size().to_dict())
