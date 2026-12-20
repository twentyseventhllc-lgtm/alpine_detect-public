"""Suit les objets bizarres d'une année à l'autre : où le modèle les place dans les autres photos, et vignettes à 10 cm.

    python -m alpdet.zone_follow <sortie.png> 2023:1318,159 2020:145,417
Registre et limite de 5 Go respectés (petites vignettes : ~0,1 Mo chacune)."""
import datetime as dt
import sys

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageDraw, ImageFont

from .flow.emerge import field
from .wms import LIMIT, total
from .zone import DIR, OUT, grab, log

T = {2017: 2017.68, 2020: 2020.62, 2023: 2023.68}


def drift(e, n, y0, y1, i, dt_=.1):
    """Déplacement d'un objet posé en surface (vitesse de surface du scénario i)."""
    F = field(i); t, t1 = T[y0], T[y1]; s = np.sign(t1 - t); e, n = np.array([float(e)]), np.array([float(n)])
    while (t1 - t) * s > 1e-9:
        h = s * min(dt_, abs(t1 - t)); u, v, _ = F.rate(e, n, np.ones(1), t); um, vm, _ = F.rate(e + h / 2 * u, n + h / 2 * v, np.ones(1), t + h / 2); e, n, t = e + h * um, n + h * vm, t + h
    return float(e[0]), float(n[0])


def small(y, E, N, m, res):
    px = int(round(m / res)); e, n = round(E - m / 2, 1), round(N - m / 2, 1); f = DIR / "vignettes" / f"{y}_{e:.1f}_{n:.1f}_{m:g}_{res:g}.jpg"; f.parent.mkdir(parents=True, exist_ok=True)
    if not f.exists():
        if total() + 1e6 > LIMIT: raise SystemExit("limite de 5 Go proche : arrêt")
        b = grab(y, e, n, m, px)
        if b is None: return Image.new("RGB", (px, px), (200, 200, 200))
        f.write_bytes(b); log("wms25_vignette_" + f.stem, len(b))
    return Image.fromarray(cv2.imread(str(f))[..., ::-1])


if __name__ == "__main__":
    out, L = sys.argv[1], []
    for a in sys.argv[2:]: y, ids = a.split(":"); d = pd.read_csv(OUT / f"couleur_{y}.csv"); L += [(int(y), int(i), d.loc[int(i)]) for i in ids.split(",")]
    P = 400; f = ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", 15); W = Image.new("RGB", (4 * (P + 6), len(L) * (P + 26)), "white"); g = ImageDraw.Draw(W); R = []
    for r, (y, i, q) in enumerate(L):
        t = r * (P + 26); W.paste(small(y, q.E, q.N, 20, .1).resize((P, P), Image.LANCZOS), (0, t + 22)); g.text((4, t + 3), f"{y} #{i}  20 m  E{q.E:.0f} N{q.N:.0f}", font=f, fill="black")
        for c, o in enumerate(sorted(T), 1):
            S = np.array([drift(q.E, q.N, y, o, k) for k in range(4)]) if o != y else np.array([[q.E, q.N]] * 4); e, n = np.median(S, 0); m = 100
            im = small(o, e, n, m, .2).resize((P, P), Image.LANCZOS); h = ImageDraw.Draw(im)
            for x, z in S: u, v = P / 2 + (x - e) * P / m, P / 2 - (z - n) * P / m; h.ellipse((u - 12, v - 12, u + 12, v + 12), outline=(255, 0, 255))
            W.paste(im, (c * (P + 6), t + 22)); g.text((c * (P + 6) + 4, t + 3), f"{o}  100 m  déplacement {np.hypot(*(np.array([e, n]) - [q.E, q.N])):.0f} m", font=f, fill="black")
            R.append(dict(annee=y, id=i, vers=o, E=e, N=n, dep_min=np.hypot(S[:, 0] - q.E, S[:, 1] - q.N).min(), dep_max=np.hypot(S[:, 0] - q.E, S[:, 1] - q.N).max()))
    W.save(out); print(pd.DataFrame(R).round(0).to_string(index=False)); print("total", round(total() / 1e9, 4), "Go")
