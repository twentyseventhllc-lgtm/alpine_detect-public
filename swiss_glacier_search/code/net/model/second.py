"""second.py: the full search path on one picture: first look at the whole cell, second look at the strongest places (second network of look2.py when the file holds one, otherwise the same network in 8 positions) -> list (row, col, number, first number)"""
from look2 import *
def find(F,img,valid,lo=-4.,most=16,keep=None):
    """keep = mask (pixels): only places on it are taken (used for the tests with painted things)"""
    if getattr(F,"net2",None) is not None: return F.find(img,valid,keep=keep)
    P=peaks(F.heat(img,valid),lo,most=60 if keep is None else 4000)
    if keep is not None: k=cv2.dilate(keep.astype(np.uint8),np.ones((21,21),np.uint8))>0; P=[p for p in P if k[min(int(p[0]),k.shape[0]-1),min(int(p[1]),k.shape[1]-1)]]
    return F.refine(P,most=most)
def limits(z,km,rates=(2,5,10,20,50)):
    """numbers that are passed by so many things per km2"""
    q=np.sort(np.asarray(z,float))[::-1]; return {k:float(q[min(len(q)-1,max(0,int(round(k*km))-1))]) if len(q) else 9. for k in rates}
