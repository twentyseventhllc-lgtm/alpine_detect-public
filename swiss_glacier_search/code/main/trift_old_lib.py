import numpy as np, cv2
def yi(a):
    """yellowness: how much blue is missing against red and green, in ln units, against the median of the ground around (15 m)"""
    a=np.maximum(a,3.); q=(np.log(a[...,0])+np.log(a[...,1]))/2-np.log(a[...,2]); m=cv2.medianBlur(q.astype(np.float32),5); big=cv2.blur(q.astype(np.float32),(31,31)); return q-big
