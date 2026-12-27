p="/data/glacier_work/search/score/colour/colscan.py"; s=open(p).read()
i=s.index("def alike(T"); s=s[:i]+'''def alike(T,rad=15.):
    """n15 = other spots of the same colour (hue within 35 degrees) within 15 m that are at least 60 percent as strong; ncell = the same in the whole cell, at least 75 percent as strong;
    opp = strongest spot of a clearly different colour that touches it, as a share of its own strength (colour seams)"""
    E,N,s,h,a,L=(T[c].values.astype(np.float32) for c in ("E","N","s","hue","area","length")); n=len(T); n15=np.zeros(n,int); nc=np.zeros(n,int); opp=np.zeros(n); w=s*np.sqrt(a)
    for i in range(n):
        dh=np.abs((h-h[i]+180)%360-180); f=dh<35; d2=(E-E[i])**2+(N-N[i])**2; f[i]=False; n15[i]=int((f&(d2<rad*rad)&(s>=.6*s[i])).sum()); nc[i]=int((f&(s>=.75*s[i])).sum()); o=(dh>90)&(d2<(.7+.25*(L+L[i]))**2); opp[i]=float(w[o].max()/w[i]) if o.any() else 0.
    return n15,nc,opp
def judge(T,E0,N0,E1,N1):
    """(things, weaker spots) with the centre inside the cell"""
    if not len(T): return T,T
    T=T.copy(); T["n15"],T["ncell"],T["opp"]=alike(T); T["opp"]=T.opp.round(2); T["ownc"]=own(T); T=T[[c for c in T.columns if c!="flight"]+["flight"]]; T=T[(T.E>=E0)&(T.E<E1)&(T.N>=N0)&(T.N<N1)]
    k=keep(T); return T[k],T[~k]
def own(T):
    """own colour (against pure grey) in the direction of the colour that stands out, as a share of the latter: near 0 or below = the ground is coloured, not the thing"""
    y=(T.own_r+T.own_g+T.own_b)/3+.04; a=(T.own_r-(T.own_g+T.own_b)/2)/y; b=.866*(T.own_g-T.own_b)/y; h=np.radians(T.hue); return ((a*np.cos(h)+b*np.sin(h))/T.s).round(2)
#          class      s    z    alike within 15 m, alike in the cell      (values from the tuning cells and painted cloth, t13_plane.py)
RULE=dict(red=(.20,7.5,12,40),pink=(.20,7.5,12,40),orange=(.30,9.5,4,8),yellow=(.27,9.5,4,8),green=(.27,9.5,4,8),turquoise=(.30,8.,4,8),blue=(.33,9.,4,6),violet=(.25,8.,4,8))
def keep(T):
    """which spots count as things: strong enough for their colour, not one of many alike (rust, plants, shade gaps), bright enough to have a colour, coloured themselves and not only against coloured ground, no colour seam"""
    y=(T.own_r+T.own_g+T.own_b)/3; ok=(T.bright>=.45)&(y>=.12)&(T.net>=.4)&(T.opp<=.8)&(T.ownc>=.35); k=np.zeros(len(T),bool)
    for c,(s,z,n,m) in RULE.items(): k|=((T.cls==c)&(T.s>=s)&(T.z>=z)&(T.n15<=n)&(T.ncell<=m)).values
    k&=~(T.cls.isin(["blue","turquoise"])&(T.B<.65)).values                       # blue things are not as dark in blue as shade
    plant=(T.cls=="green")&(T.hue<105)&(T.s<.45)&((T.NIR.fillna(9)>1.25)|(T.n15>=2)); return k&ok.values&~plant.values
'''
open(p,"w").write(s)
