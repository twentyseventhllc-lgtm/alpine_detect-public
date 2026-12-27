S="/data/glacier_work/search/score/colour/"
p=S+"colscan.py"; s=open(p).read()
s=s.replace('''    k&=~(T.cls.isin(["blue","turquoise"])&(T.B<.65)).values ''','''    if rule is None: k&=~(T.cls.isin(["red","pink"])&(T.z<12)&(T.ncell>10)).values   # faint reddish specks by the dozen = colour noise and reddish gravel
    k&=~(T.cls.isin(["blue","turquoise"])&(T.B<.65)).values ''')
open(p+".new","w").write(s); import os; os.replace(p+".new",p)
