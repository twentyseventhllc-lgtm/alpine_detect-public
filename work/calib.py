import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd
from scipy.spatial import cKDTree
from alpdet import inject as I
import alpdet.detect as D
rng = np.random.default_rng(0)
sd_ = (-0.315,-0.949)
bgs = {k: I._load_bg(k)[:800,:800] for k in ('alpage','moraine')}
sets = [(2.0,3.0,2.0),(2.5,4.0,2.5),(3.0,4.5,3.0),(3.0,5.0,3.0),(3.5,5.5,3.5)]
rows=[]
for name,bg in bgs.items():
    base = I.degrade(bg)
    h,w = bg.shape[:2]
    ys,xs = np.mgrid[40:h-40:48, 40:w-40:48]; n=ys.size
    objs = pd.DataFrame(dict(cx=xs.ravel()+rng.uniform(-6,6,n), cy=ys.ravel()+rng.uniform(-6,6,n)))
    objs['color']=rng.choice(list(I.COLORS)[:3], n); objs['rgb']=[I.COLORS[c] for c in objs.color]
    objs['length_m']=rng.choice([0.75,1.0,1.5,2.0,3.0], n); objs['length_px']=objs.length_m/0.25; objs['width_px']=objs.length_px/2.4
    objs['height_m']=np.clip(objs.length_m*0.6,0.15,1.5); objs['theta']=rng.uniform(0,np.pi,n)
    img = I.degrade(I.render(bg, objs, sd_))
    for zl,zh,lt in sets:
        D.Z_LOW, D.Z_HIGH, D.LOG_THR = zl,zh,lt
        d0,_ = D.detect(base, sd_); d,_ = D.detect(img, sd_)
        dist,_ = cKDTree(d[['cx','cy']].values).query(objs[['cx','cy']].values)
        det = dist <= np.maximum(2, objs.length_px/2)
        r = objs.assign(det=det).groupby(['length_m']).det.mean().round(2).to_dict()
        rc = objs.assign(det=det).groupby(['color']).det.mean().round(2).to_dict()
        rows.append((name,zl,zh,lt, round(len(d0)/(h*w*0.0625/1e4)), r, rc))
for r in rows: print(r)
