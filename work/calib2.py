import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, cv2
from scipy.spatial import cKDTree
from alpdet import inject as I
import alpdet.detect as D
from alpdet.imio import luminance
rng = np.random.default_rng(0)
sd_ = (-0.315,-0.949)
bg = I._load_bg('alpage')[:800,:800]
h,w = bg.shape[:2]
ys,xs = np.mgrid[40:h-40:48, 40:w-40:48]; n=ys.size
objs = pd.DataFrame(dict(cx=xs.ravel()+rng.uniform(-6,6,n), cy=ys.ravel()+rng.uniform(-6,6,n)))
objs['color']=rng.choice(list(I.COLORS)[:3], n); objs['rgb']=[I.COLORS[c] for c in objs.color]
objs['length_m']=rng.choice([0.75,1.0,1.5,2.0,3.0], n); objs['length_px']=objs.length_m/0.25; objs['width_px']=objs.length_px/2.4
objs['height_m']=np.clip(objs.length_m*0.6,0.15,1.5); objs['theta']=rng.uniform(0,np.pi,n)
img = I.degrade(I.render(bg, objs, sd_))
D.Z_LOW, D.Z_HIGH, D.LOG_THR = 2.5,4.0,2.5
Lb = luminance(bg)
objs['bgL'] = [np.median(Lb[int(o.cy)-8:int(o.cy)+8, int(o.cx)-8:int(o.cx)+8]) for o in objs.itertuples()]
objs['objL'] = [0.299*c[0]+0.587*c[1]+0.114*c[2] for c in objs.rgb]
objs['dL'] = (objs.objL-objs.bgL).abs()
# all components regardless of filters
L = luminance(img); z,sd = D.local_z(L)
d,_ = D.detect(img, sd_)
dist,idx = cKDTree(d[['cx','cy']].values).query(objs[['cx','cy']].values)
objs['det'] = dist <= np.maximum(2, objs.length_px/2)
objs['zc'] = [z[int(o.cy), int(o.cx)] for o in objs.itertuples()]
for pol in (1,-1):
    lab, df = D.components(z, img, pol)
    objs[f'comp{pol}'] = [lab[int(o.cy)-1:int(o.cy)+2, int(o.cx)-1:int(o.cx)+2].max() for o in objs.itertuples()]
    objs[f'len{pol}'] = [df.length.values[c-1] if c>0 else np.nan for c in objs[f'comp{pol}']]
print(objs.groupby(pd.cut(objs.dL,[0,20,40,60,100,200])).det.agg(['mean','size']))
m = objs[~objs.det]
print(m[['color','length_m','dL','zc','comp1','len1','comp-1','len-1']].round(1).head(25).to_string())
