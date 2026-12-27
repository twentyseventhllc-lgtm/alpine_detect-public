import sys; S="/data/glacier_work"; import pandas as pd,numpy as np
pd.set_option("display.width",250); pd.set_option("display.max_columns",40)
for t in sys.argv[1:]:
    T=pd.read_csv(S+f"/search/score/colour/out/smp_{t}_colour.csv"); D=pd.read_csv(S+f"/search/score/colour/out/smp_{t}_cells.csv"); km=D[D.part=="colour"].km.sum(); print("==",t,"km2",round(km,2),"all spots",len(T))
    for c in ("red","pink","orange","yellow","green","turquoise","blue","violet"):
        q=T[T.cls==c]; print("  %-10s"%c," per km2:"," ".join(f"s>{s}:{(q.s>s).sum()/km:.0f}" for s in (.14,.2,.25,.3,.35,.4,.5,.6)),"| z>9 & s>",".25 %.0f .3 %.0f .4 %.0f"%tuple(((q.s>s)&(q.z>9)).sum()/km for s in (.25,.3,.4)),"| + net .5-2: .25 %.0f .3 %.0f .4 %.0f"%tuple(((q.s>s)&(q.z>9)&q.net.between(.5,2)).sum()/km for s in (.25,.3,.4)))
