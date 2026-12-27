"""t05_map.py: how R,G,B of the 16 bit infrared file turn into the R,G,B of the picture file (same strip): fit per band and with crosstalk"""
import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search",S+"/tools",S+"/search/score/colour"]; sys.dont_write_bytecode=True
import numpy as np,cv2; from t04_known import patch,KN
Q={k[0]:k for k in KN}
for a,b in (("finster_red","finster_red_rgb"),("findel_red_c","findel_red_rgb"),("party","party_b_rgb")):
    p,q=patch(*Q[a]),patch(*Q[b]); dx,dy=(p["E0"]-q["E0"])/.1,(q["N1"]-p["N1"])/.1; print("==",a,b,"offset of the grids in pixels",round(dx,2),round(dy,2))
    x=cv2.GaussianBlur(p["img"][...,1:4].astype(np.float32),(0,0),1.5); y=cv2.GaussianBlur(q["img"].astype(np.float32),(0,0),1.5); h=min(x.shape[0],y.shape[0]); w=min(x.shape[1],y.shape[1])
    best=None
    for sy in range(-6,7,1):                                                     # the strips of two flights may be shifted a little
        for sx in range(-6,7,1):
            u=x[20:h-20:7,20:w-20:7,1]; v=y[20+sy:h-20+sy:7,20+sx:w-20+sx:7,1]; c=np.corrcoef(u.ravel(),v.ravel())[0,1]
            if best is None or c>best[0]: best=(c,sy,sx)
    c,sy,sx=best; u=x[20:h-20:3,20:w-20:3].reshape(-1,3)/65535; v=y[20+sy:h-20+sy:3,20+sx:w-20+sx:3].reshape(-1,3)/255; print("   best shift",sy,sx,"correlation",round(float(c),3))
    for i in range(3):
        A=np.c_[u[:,i],np.ones(len(u))]; w1=np.linalg.lstsq(A,v[:,i],rcond=None)[0]; e=v[:,i]-A@w1; g=np.polyfit(np.log(np.maximum(u[:,i],1e-4)),np.log(np.maximum(v[:,i],1e-3)),1)
        A2=np.c_[u,np.ones(len(u))]; w2=np.linalg.lstsq(A2,v[:,i],rcond=None)[0]; e2=v[:,i]-A2@w2
        print("   band","RGB"[i],"out = %.2f*x %+.3f (rest %.3f of spread %.3f) | log slope %.2f | all bands"%(w1[0],w1[1],e.std(),v[:,i].std(),g[0]),np.round(w2,2),"rest %.3f"%e2.std())
    print("   medians 16 bit",np.round(np.median(u,0),3),"8 bit",np.round(np.median(v,0),3),"5 percent",np.round(np.percentile(u,5,0),3),np.round(np.percentile(v,5,0),3),"95",np.round(np.percentile(u,95,0),3),np.round(np.percentile(v,95,0),3))
