"""at.py E N OUT.jpg [SIZE=6] [Y0=2015] [Y1=2026] [COLS=6]: any place on every photo of these years (no ground matching): strong colours, natural below"""
import sys; from lib import *; E,N=float(sys.argv[1]),float(sys.argv[2]); a=sys.argv[4:]; z=float(a[0]) if a else 6.; y0=int(a[1]) if len(a)>1 else 2015; y1=int(a[2]) if len(a)>2 else 2026; n=int(a[3]) if len(a)>3 else 6; Z=250; T=[]
for t,s,d in photos(E,N,max(10.,z/2+2),y0,y1): T.append(np.vstack([frame(ticks(bar(label(strong(d,E,N,z,Z),t),z,1 if z<12 else 5))),frame(label(natural(d,E,N,z,Z),"natural"))])); print(t,s,"pixel",round(d["res"],2))
save(sys.argv[3],grid(T,n)); print(sys.argv[3])
