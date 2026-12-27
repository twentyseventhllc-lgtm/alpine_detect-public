p="/data/glacier_work/search/score/colour/colscan.py"; s=open(p).read()
i=s.index("def keep(T)"); s=s[:i]+'''TH=dict(s=.25,z=7.,bright=.5,ownc=.35,net=.4,opp=.8)
def own(T):
    """own colour (against pure grey) in the direction of the colour that stands out, as a share of the latter: near 0 or below = the ground is coloured, not the thing"""
    y=(T.own_r+T.own_g+T.own_b)/3+.04; a=(T.own_r-(T.own_g+T.own_b)/2)/y; b=.866*(T.own_g-T.own_b)/y; h=np.radians(T.hue); return ((a*np.cos(h)+b*np.sin(h))/T.s).round(2)
def keep(T):
    """which spots count as things. Reddish ones (red, pink): weak ones too, stones are not of that colour. Orange and yellow: stronger than rust and few alike. Green: not plant-like. Blue side: brighter in blue than shade and stronger than ice and water"""
    o=own(T); y=(T.own_r+T.own_g+T.own_b)/3; ok=(T.bright>=TH["bright"])&(y>=.12)&(T.net>=TH["net"])&(T.opp<=TH["opp"])&(o>=TH["ownc"]); c=T.cls; pl=(T.NIR.fillna(0)>1.3)&(T.G>=T.R)
    red=c.isin(["red","pink"])&(T.s>=TH["s"])&(T.z>=TH["z"])&(T.R>=.6)&(T.n15<=12)
    ora=(c=="orange")&(T.s>=.50)&(T.z>=9)&(T.n15<=3); yel=(c=="yellow")&(T.s>=.45)&(T.z>=9)&(T.n15<=3); gre=(c=="green")&~pl&(T.z>=9)&(T.n15<=3)&(((T.hue>=100)&(T.s>=.35))|(T.s>=.50))
    blu=c.isin(["turquoise","blue"])&(T.s>=.45)&(T.z>=9)&(T.B>=.85)&(T.n15<=3); vio=(c=="violet")&(T.s>=.35)&(T.z>=9)&(T.B>=.8)&(T.n15<=3)
    return ok&(red|ora|yel|gre|blu|vio)
'''
s=s.replace('''    T=T.copy(); T["n15"],T["opp"]=alike(T); T["opp"]=T.opp.round(2);''','''    T=T.copy(); T["n15"],T["opp"]=alike(T); T["opp"]=T.opp.round(2); T["ownc"]=own(T);''')
open(p,"w").write(s)
