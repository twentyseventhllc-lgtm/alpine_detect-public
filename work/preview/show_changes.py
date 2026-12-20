import sys; sys.path.insert(0,'.')
import numpy as np, pandas as pd, cv2
from alpdet.imio import read_rgb
from alpdet.chips import crop, contact_sheet
from alpdet.tiles import Tile
tile, mode, n, out = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4]
e, nn = map(int, tile.split('-'))
c = pd.read_csv(f'work/tiles/{tile}/changes.csv')
imgs = {y: read_rgb(Tile(y,e,nn).path)[0] for y in (2020,2023)}
s = c.sort_values('score_change', ascending=False).head(n) if mode=='top' else c.sample(min(n,len(c)), random_state=1)
chips=[]; caps=[]
for r in s.itertuples():
    a = cv2.resize(crop(imgs[r.year], r.x_px, r.y_px, 96), (192,192), interpolation=cv2.INTER_CUBIC)
    b = cv2.resize(crop(imgs[r.other_year], r.x_px, r.y_px, 96), (192,192), interpolation=cv2.INTER_CUBIC)
    chips += [a,b]; caps += [f"{r.year} p{r.polarity:+d} z{r.zpeak:.1f} sc{r.score_change:.2f}", f"{r.other_year}"]
cv2.imwrite(out, contact_sheet(chips,caps,cols=8)[...,::-1])
