S="/data/glacier_work/search/score/colour/"; import os
p=S+"colscan.py"; s=open(p).read(); i=s.index('    plant=(T.cls=="green")')
s=s[:i]+'''    N=T.NIR.astype(float); nr=N/T.R.clip(lower=.05); has=N.notna()                 # with infrared: plants glow in it, shade, water and ice are dark in it, dyed cloth and plastic are neither
    plant=np.where(has,T.hue.between(48,105)&(nr>=1.35)&(T.s<.8),(T.cls=="green")&(T.hue<105)&(T.s<.45)); shade=has&T.cls.isin(["blue","turquoise","violet"])&(N<.65)&(T.s<.7)
    return k&ok.values&~plant.astype(bool)&~shade.values
'''
open(p+".new","w").write(s); os.replace(p+".new",p)
