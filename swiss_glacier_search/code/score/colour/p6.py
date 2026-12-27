S="/data/glacier_work/search/score/colour/"
p=S+"colscan.py"; s=open(p).read()
i=s.index("#          class      s    z"); j=s.index("def keep(T):")
s=s[:i]+'''#          class      s    z   alike within 15 m, alike in the cell      (from the tuning cells of 2024, 2025, 2026 and painted cloth, t16_rules.py: about 15 things per km2)
RULE=dict(red=(.17,6.5,12,40),pink=(.17,6.5,12,40),orange=(.27,8.5,5,12),yellow=(.24,8.5,5,12),green=(.24,8.5,5,12),turquoise=(.25,7.,5,10),blue=(.28,8.,5,8),violet=(.20,7.,5,10))
WEAK=dict(red=(.15,5.5,15,60),pink=(.15,5.5,15,60),orange=(.22,7.,8,20),yellow=(.18,7.,8,20),green=(.18,7.,8,20),turquoise=(.20,6.,8,15),blue=(.22,6.5,8,15),violet=(.16,6.,8,15))         # about 70 per km2, kept in a file of their own
'''+s[j:]
s=s.replace("def keep(T):","def keep(T,rule=None):").replace("in RULE.items()","in (rule or RULE).items()").replace("k=keep(T); return T[k],T[~k]","k=keep(T); return T[k],T[~k&keep(T,WEAK)]")
s=s.replace("zlo=3.2,slo=.10,zhi=5.,raw=False","zlo=3.2,slo=.10,zhi=5.")
open(p,"w").write(s)
p=S+"t10_tune.py"; s=open(p).read(); s=s.replace("g,w=judge(T,e,n,e+200,n+200); return tag,f\"{e}_{n}\",pd.concat([g,w]) if len(T) else T,dt","T=full(T,e,n); return tag,f\"{e}_{n}\",T,dt"); s=s.replace("def one(a):","def full(T,e,n):\n    if not len(T): return T\n    import colscan as c\n    T=T.copy(); T[\"n15\"],T[\"ncell\"],T[\"opp\"]=c.alike(T); T[\"ownc\"]=own(T); return T[(T.E>=e)&(T.E<e+200)&(T.N>=n)&(T.N<n+200)]\ndef one(a):"); open(p,"w").write(s)
