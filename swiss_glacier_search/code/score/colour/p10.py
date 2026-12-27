S="/data/glacier_work/search/score/colour/"; import os
p=S+"colscan.py"; s=open(p).read()
i=s.index("RULE=dict("); j=s.index("WEAK=dict(")
s=s[:i]+"RULE=dict(red=(.16,6.,12,40),pink=(.16,6.,12,40),orange=(.25,7.5,6,15),yellow=(.20,7.5,6,15),green=(.20,7.5,6,15),turquoise=(.22,6.5,6,12),blue=(.25,7.,6,10),violet=(.18,6.5,6,12))\n"+s[j:]
s=s.replace("violet=(.16,6.,8,15))         # about 70 per km2","violet=(.16,6.,8,15))         # together about 70 per km2"); open(p+".new","w").write(s); os.replace(p+".new",p)
