import numpy as np
def fold(E,N,seed,k=5,c=2000.):
    b=(np.floor(np.asarray(E)/c)*7919+np.floor(np.asarray(N)/c)).astype(np.int64); u,j=np.unique(b,return_inverse=True); return (np.random.RandomState(seed).permutation(len(u))%k)[j]
