S="/data/glacier_work/search/score/colour/"; import os
p=S+"colscan.py"; s=open(p).read(); i=s.index("    N=T.NIR.astype(float); nr="); j=s.index("    return k&ok.values&~plant")
e=s.index("\n",j)+1
s=s[:i]+'''    N=T.NIR.astype(float); nr=N/T.R.clip(lower=.05); has=N.notna()                 # infrared: plants glow in it, shade, water and ice are dark in it. CLOTH OFTEN GLOWS TOO (known pieces 1.5 to 1.9), so only dark yellow-green things go with the plants
    plant=np.where(has,T.hue.between(48,105)&(nr>=PLANT[0])&(T.R<PLANT[1])&(T.s<.8),(T.cls=="green")&(T.hue<105)&(T.s<.45)).astype(bool); shade=(has&T.cls.isin(["blue","turquoise","violet"])&(N<.65)&(T.s<.7)).values
    if rule is not None: plant=shade=np.zeros(len(T),bool)                        # the weak table keeps them all: nothing is lost through the infrared rule
    return k&ok.values&~plant&~shade
'''+s[e:]
s=s.replace("def keep(T,rule=None):","PLANT=(1.35,1.0)                                                            # infrared/red at least, red at most (both against the surroundings)\ndef keep(T,rule=None):",1)
open(p+".new","w").write(s); os.replace(p+".new",p)
