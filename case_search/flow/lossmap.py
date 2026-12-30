"""Turns the written ways in which somebody may have been lost into a probability map (points with weights).

A loss file (validation/loss/ID.json or cases/loss/ID.json) lists hypotheses:
  {"id", "area", "date": year fraction, "hypotheses": [{"name", "p", "kind": "route" | "point" | "area" | "fall" | "avalanche", "line": [[E, N], ...], "sigma": metres, "depth": [min, max]}]}
route: anywhere along the line, more likely on crevassed ice; fall / avalanche: starts on the line and runs down the steepest way on the 10 m height model until friction and drag have stopped it (rundown).
Parts of a hypothesis that end on rock are kept as "not on ice" and reported.
"""
import json
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import LineString, Point, Polygon
from .grids import DX
from .track import bil


def crevasse(ice):
    """Rough index 0.3-1 of how crevassed the ice is: stretching speed of the surface (model B1m) and steepness."""
    f = ice.fields[6]; u, v = f["us"] * f["e"], f["us"] * f["n"]; uy, ux = np.gradient(u, DX); vy, vx = np.gradient(v, DX); uy, vy = -uy, -vy; e = (ux + vy) / 2 + np.sqrt(((ux - vy) / 2) ** 2 + ((uy + vx) / 2) ** 2); gy, gx = np.gradient(ndi.gaussian_filter(f["z"], 1.5), DX); return .3 + .7 * np.clip(np.maximum(e / .06, np.hypot(gx, gy) / .7), 0, 1)


def rundown(ice, E, N, mu, drag, rng, noise=50.):
    """Fall or slide down the steepest way: the energy of the moving body (as a height h) grows with the drop, shrinks by friction (mu) and drag, and the body stops where it is used up.
    dh = drop - mu * distance - h * path / drag.  Bodies: mu about 0.6, drag 200 m (about 40 m/s at most on a 50 degree slope); avalanches: mu about 0.4, drag 400 m."""
    from .model import fill, raw
    g = raw(ice.area); z = getattr(ice, "_z30", None)
    if z is None: z = ice._z30 = ndi.gaussian_filter(fill(g["z10"].astype(float)), 1.5); ice._g30 = np.gradient(z, 10.)
    e0, n1 = g["z10_origin"]; hat = lambda x, y, a: bil(a, (n1 - y) / 10 - .5, (x - e0) / 10 - .5); x, y = E.copy(), N.copy(); go = np.ones(len(x), bool); vx = vy = np.zeros(len(x)); L = np.zeros(len(x)); h = np.ones(len(x)); gy, gx = ice._g30; zc = hat(x, y, z)
    for k in range(700):
        a, b = -hat(x, y, gx), hat(x, y, gy); s = np.maximum(np.hypot(a, b), 1e-6); vx, vy = .6 * vx + .4 * a / s, .6 * vy + .4 * b / s; c = np.maximum(np.hypot(vx, vy), 1e-6); x, y = np.where(go, x + 10 * vx / c, x), np.where(go, y + 10 * vy / c, y); zn = hat(x, y, z); drop = zc - zn; h = np.where(go, h + drop - mu * 10 - h * np.hypot(10, drop) / drag, h); zc = np.where(go, zn, zc); L = np.where(go, L + 10, L); go &= ~((h <= 0) & (L > 120)); h = np.maximum(h, 0)
        if not go.any(): break
    q = rng.normal(0, noise, (2, len(x))); return x + q[0], y + q[1]


def sample(ice, loss, n=20000, seed=0):
    rng = np.random.default_rng(seed); P = np.array([h["p"] for h in loss["hypotheses"]], float); P /= P.sum(); cr = crevasse(ice); out = []
    for h, p in zip(loss["hypotheses"], P):
        m = int(round(n * p)); L = np.array(h["line"], float); s = float(h.get("sigma", 150)); k = h["kind"]; big = m * 4
        if m == 0: continue
        if k == "point": x, y = L[0, 0] + rng.normal(0, s, big), L[0, 1] + rng.normal(0, s, big)
        elif k == "area":
            g = Polygon(L); a = g.bounds; x, y = [], []
            import shapely
            while len(x) < big: u, v = rng.uniform(a[0], a[2], big), rng.uniform(a[1], a[3], big); ok = shapely.contains_xy(g, u, v); x, y = np.r_[x, u[ok]], np.r_[y, v[ok]]
            x, y = x[:big], y[:big]
        else:
            g = LineString(L); w = rng.uniform(0, g.length, big); import shapely; q = shapely.line_interpolate_point(g, w); x, y = shapely.get_x(q) + rng.normal(0, s, big), shapely.get_y(q) + rng.normal(0, s, big)
        if k in ("fall", "avalanche"): mu = rng.uniform(.45, .8, big) if k == "fall" else rng.uniform(.3, .5, big); x, y = rundown(ice, x, y, mu, (200. if k == "fall" else 400.) * np.exp(rng.normal(0, .4, big)), rng)
        i, j = (ice.y[0] - y) / DX, (x - ice.x[0]) / DX; inside = (i >= 0) & (j >= 0) & (i < cr.shape[0] - 1) & (j < cr.shape[1] - 1); on = inside & (bil(ice.m73.astype(float), np.clip(i, 0, None), np.clip(j, 0, None)) > .5); w = np.where(on, 1., 0.)
        if k == "route" and h.get("crevasses", True): w = w * bil(cr, np.clip(i, 0, None), np.clip(j, 0, None))
        d = h.get("depth", {"route": [2, 30], "point": [0, 20], "area": [0, 20], "fall": [0, 6], "avalanche": [0, 6]}[k])
        if w.sum() == 0: print("  nothing of", h["name"], "is on ice"); continue
        q = rng.choice(big, m, p=w / w.sum()); out.append(np.c_[x[q], y[q], rng.uniform(*d, m), np.full(m, loss["hypotheses"].index(h)), np.full(m, on.mean())])
    return np.concatenate(out)


def load(path): return json.load(open(path))
