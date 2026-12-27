"""zl.py LIST.csv OUT_PREFIX i,i,i ... : zoom of chosen lines of a list through orig.py (natural 3 m | strong 3 m | natural 8 m | natural 30 m), 8 places per picture"""
import sys,subprocess as sp,pandas as pd
L=pd.read_csv(sys.argv[1]); I=[int(x) for x in sys.argv[3].split(",")]; P=[]
for k in range(0,len(I),8):
    a=[f"{L.E[i]:.1f},{L.N[i]:.1f},{L.flight[i]},{i}" for i in I[k:k+8]]; P.append(sp.Popen([sys.executable,"-W","ignore","orig.py",f"{sys.argv[2]}_{k//8}.jpg"]+a,stdout=sp.DEVNULL))
for p in P: p.wait()
