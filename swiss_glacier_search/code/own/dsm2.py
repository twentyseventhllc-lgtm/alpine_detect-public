import sys; S="/data/glacier_work"; sys.path[:0]=[S+"/search/score/colour",S+"/search"]; sys.dont_write_bytecode=True
import numpy as np,cv2,fastread; from nirsweep3 import K
def surf(k,E,N,s):
    d=fastread.read(K[k]["dsm"],E-s,N-s,E+s,N+s,conns=3); a=d["img"][...,0].astype(float); a[(a<1000)|(a>4500)]=np.nan; return a,d["res"],d["E0"],d["N1"]
for nm,k,E,N,az,el in (("Finsteraar","kry-2025-09-18t11020000",2654826.5,1155272.1,None,None),("Gries","kry-2025-09-06t09090000",2667653.1,1143434.9,None,None)):
    a,r,E0,N1=surf(k,E,N,30); cx,cy=int((E-E0)/r),int((N1-N)/r); print(nm,k,"height pixel",r,"height",a[cy,cx].round(2))
    h=cv2.GaussianBlur(np.nan_to_num(a,nan=np.nanmean(a)),(0,0),5/r/2); c=(a-h)[cy-6:cy+7,cx-6:cx+7]; print("height above the smooth surface (m), %.1f m pixels, north on top, thing in the middle"%r)
    for row in c: print("  "," ".join("%+5.2f"%v for v in row))
    if nm=="Gries":
        z=a[cy-10:cy+11,cx-10:cx+11]-a[cy,cx]; print("relative height, 21 x 21"); [print("  "," ".join("%+5.1f"%v for v in row[::2])) for row in z[::2]]
