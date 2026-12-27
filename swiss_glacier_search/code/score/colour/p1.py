p="/data/glacier_work/search/score/colour/colscan.py"; s=open(p).read()
s=s.replace('''        fl=.016**2; vA=m(a*a)+fl; vB=m(b*b)+fl; cv=m(a*b); D=vA*vB-cv*cv; iA,iB,iC=up(vB/D),up(vA/D),up(-cv/D); z=np.sqrt(np.maximum(iA*a*a+iB*b*b+2*iC*a*b,0))
''','''        fl=.016**2; vA=m(a*a)+fl; vB=m(b*b)+fl; cv=m(a*b); D=vA*vB-cv*cv; iA,iB,iC=up(vB/D),up(vA/D),up(-cv/D); z=np.sqrt(np.maximum(iA*a*a+iB*b*b+2*iC*a*b,0))
        if it: dk=dark_noise(a,b,yy,valid); z/=np.sqrt(np.maximum(1,dk/up((vA+vB)/2)))
''')
s=s.replace('''S1=dict(''','''def dark_noise(a,b,y,valid):
    """colour noise (variance) of the dark pixels of this picture by brightness: the camera noise in deep shade is strongly coloured"""
    e=np.array([.02,.04,.06,.08,.10,.125,.15,.18,.22]); yy,q,v=y[::3,::3],(a*a+b*b)[::3,::3],valid[::3,::3]; V=[]
    for lo,hi in zip(e[:-1],e[1:]): k=v&(yy>=lo)&(yy<hi); V.append(np.median(q[k])/1.386 if k.sum()>150 else np.nan)
    V=np.array(V); c=(e[1:]+e[:-1])/2; ok=np.isfinite(V)
    if not ok.any(): return np.zeros_like(y)
    return np.where(y<.22,np.interp(y,c[ok],V[ok]),0).astype(np.float32)
S1=dict(''')
s=s.replace("(y>.06)","(y>.09)")
open(p,"w").write(s)
