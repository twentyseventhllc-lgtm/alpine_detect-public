"""Ice under and around a case: bed from radar, height of the surface through time, ice discharge from mass balance, and speeds.

Speeds of B1  = ITS_LIVE map (measured from satellites), changed through time like the discharge.
Speeds of B1m = discharge that carries away exactly what the snow brings (mass balance minus height change), divided by the ice thickness.
Depth of a body: r = height above the bed / ice thickness; dr/dt = -psi(r) b / H (exact for steady ice; see README).
"""
import functools, json, sys
import numpy as np
from scipy import ndimage as ndi
from scipy.interpolate import griddata
from .grids import AREAS, DX, OUT, ROOT
from . import smb

POW = .5; EPOCHS = np.array([1920., 1930, 1940, 1950, 1960, 1970, 1980, 1990, 2000, 2010, 2020, 2027]); N_GLEN, A, RG = 3, 75e-9, 900 * 9.81 / 1000   # A in kPa^-3 a^-1 x 1e-3 (temperate ice), pressures in kPa


def gsm(a, s, m):
    """Gaussian smoothing inside a mask only (s in cells)."""
    w = ndi.gaussian_filter(m.astype(float), s); return np.where(m, ndi.gaussian_filter(np.where(m, a, 0.), s) / np.maximum(w, 1e-6), 0.)


def fill(a):
    bad = ~np.isfinite(a); return a[tuple(ndi.distance_transform_edt(bad, return_distances=False, return_indices=True))] if bad.any() else a


def route(z, a, m):
    """Discharge (m3/yr) through every cell: the source a (m/yr) is passed to all lower neighbours, share by slope. z must be smooth."""
    ny, nx = z.shape; Q = np.where(m, a, 0.) * DX * DX; o = np.argsort(-z, axis=None); D = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]; L = [2 ** .5, 1, 2 ** .5, 1, 1, 2 ** .5, 1, 2 ** .5]; zf, Qf, mf = z, Q, m
    for k in o:
        i, j = divmod(int(k), nx)
        if not mf[i, j]: continue
        q = Qf[i, j]
        if q <= 0: Qf[i, j] = 0.; continue
        w = []; zz = zf[i, j]
        for (di, dj), l in zip(D, L):
            p, r = i + di, j + dj
            if 0 <= p < ny and 0 <= r < nx and mf[p, r] and zf[p, r] < zz: w.append((p, r, (zz - zf[p, r]) / l))
        s = sum(t for *_, t in w)
        for p, r, t in w: Qf[p, r] += q * t / s
    return Qf


def sinks(z, m):
    """Fill closed basins inside the ice so that everything can flow out over the margin."""
    from skimage.morphology import reconstruction
    big = np.nanmax(z) + 100; seed = np.where(m & ndi.binary_erosion(m), big, z); zz = np.where(m, z, z); r = reconstruction(seed, zz, method="erosion"); return r + 1e-4 * ndi.distance_transform_edt(m)


@functools.lru_cache(None)
def raw(area): return {k: v for k, v in np.load(OUT / f"{area}.npz", allow_pickle=True).items()}


class Ice:
    def __init__(s, area, seed=None):
        g = raw(area); s.area, s.x, s.y = area, g["x"], g["y"]; s.z24 = fill(g["z"]); z80 = np.where(np.isfinite(g["z80"]), g["z80"], s.z24); s.m16 = g["m16"]; s.m73 = g["m73"] | g["m16"]; s.lab, s.ids = g["lab"], list(g["ids"]); s.names = json.loads(str(g["names"]))
        rock = ~(s.m73 | g["m31"]); d = z80 - s.z24; z80 = z80 - np.median(d[rock]); s.t24 = float(np.median(g["zyear"][g["zyear"] > 0]))
        # date of the old map and measured mean balance: from the GLAMOS volume change table, area-weighted over the glaciers of the area
        G = smb.geodetic(); D, W, Bg = [], [], []
        for i, k in enumerate(s.ids):
            r = [q for q in G.get(k, []) if q["s0"].startswith("dhm25") and q["t1"] > 2015]
            if r: a = float((s.lab == i + 1).sum()); q = r[-1]; D.append(q["t0"]); W.append(a); Bg.append(q)
        s.t80 = float(np.average(D, weights=W)) if W else 1985.; s.years = np.arange(1900, 2028); P = smb.profile(area, s.years)
        s.mice = s.m73; dz = np.where(s.m73, np.clip(z80 - s.z24, -15, 200), 0); s.dz = np.where(s.m73, gsm(dz, 1.5, s.m73), 0)
        # every glacier of the area gets its own shift of the balance, so that its mean between the two heights equals the measured height change
        near = ndi.distance_transform_edt(s.lab == 0, return_distances=False, return_indices=True); s.lab73 = np.where(s.m73, s.lab[tuple(near)], 0); s.P = P; sel = (s.years > s.t80) & (s.years <= s.t24); hz = np.histogram(np.concatenate([s.z24[s.m16], z80[s.m73]]), bins=np.r_[smb.ZG - 25, smb.ZG[-1] + 25])[0]; hz = hz / hz.sum()
        base = lambda q: P @ (np.histogram(np.concatenate([s.z24[q & s.m16], z80[q]]), bins=np.r_[smb.ZG - 25, smb.ZG[-1] + 25])[0] / max((q & s.m16).sum() + q.sum(), 1)); need = lambda q: -s.dz[q].sum() / ((q.sum() + (q & s.m16).sum()) / 2) / (s.t24 - s.t80) - base(q)[sel].mean()
        s.shift = need(s.m73); s.bmean = base(s.m73) + s.shift; s.sh = np.full(z80.shape, s.shift)
        for i in range(1, len(s.ids) + 1):
            q = s.lab73 == i; w = q.sum() * .0025; w = w / (w + .5)
            if q.any(): s.sh[q] = w * np.clip(need(q), s.shift - 1.5, s.shift + 1.5) + (1 - w) * s.shift
        # share of the height change 1980-2024 already undone at time t (1 = heights of the old map)
        cum = np.cumsum(s.bmean); c = lambda t: np.interp(t, s.years + .75, cum); s.F = lambda t: np.clip((c(s.t24) - c(t)) / (c(s.t24) - c(s.t80)), -.15, 2.0)
        s.radar = g["radar"]; s.its = (g["v_u"], g["v_w"], g["v_v"]); s.make_bed()

    def surf(s, t): return s.z24 + s.dz * s.F(t)
    def bal(s, t, z, sh=None):
        """b at height z, year t (glaciological year ending in t); sh = shift of the glacier at the place."""
        k = np.clip(np.asarray(t).astype(int) - s.years[0], 0, len(s.years) - 1); u = np.clip((z - smb.ZG[0]) / 50, 0, len(smb.ZG) - 1.001); i = u.astype(int); f = u - i; return s.P[k, i] * (1 - f) + s.P[k, i + 1] * f + (s.sh if sh is None else sh)

    def flux(s, t0, t1, m, z):
        """Discharge per metre of width (m2/yr), mean of the years t0-t1, over ice m with surface z."""
        yy = np.arange(int(t0), int(t1)); b = np.mean([s.bal(y, z) for y in yy], 0); b = np.where(m, b, 0); L = np.where(m, s.lab73, 0); n = np.maximum(np.bincount(L[m], minlength=len(s.ids) + 1), 1); p = np.where(m, np.maximum(s.dz, 0) + 3, 0); mb, mp = (np.bincount(L[m], v[m], len(s.ids) + 1) / n for v in (b, p)); a = np.where(m, b - mb[L] * p / np.maximum(mp[L], .1), 0)
        zs = gsm(z, 3, m); zs = np.where(m, zs, z); Q = route(sinks(zs, m), a, m); gy, gx = np.gradient(zs, DX); th = np.arctan2(gy, gx); w = DX * (np.abs(np.cos(th)) + np.abs(np.sin(th))); return Q / w, a

    def make_bed(s):
        z = s.surf(2016.); m = s.m16 | (s.m73 & (s.dz * s.F(2016.) > 8)); q, _ = s.flux(1990, 2016, m, z); q = gsm(q, 2.5, m); zs = gsm(z, 3, m); gy, gx = np.gradient(np.where(m, zs, z), DX); sl = np.clip(np.hypot(gx, gy), .04, 1.2); sl = gsm(sl, 2, m)
        edge = ndi.distance_transform_edt(m) * DX; h = (q * (N_GLEN + 2) / (2 * A * .5 ** 0 * (RG * sl) ** N_GLEN) + 1) ** (1 / (N_GLEN + 2)); h = np.where(m, h, 0); h = np.minimum(h, edge * 1.2)
        R = s.radar; s.nr = 0
        if len(R):
            i, j = ((s.y[0] + DX / 2 - R[:, 1]) // DX).astype(int), ((R[:, 0] - s.x[0] + DX / 2) // DX).astype(int); ok = (i >= 0) & (i < m.shape[0]) & (j >= 0) & (j < m.shape[1]); i, j, bed = i[ok], j[ok], R[ok, 3]; n = np.zeros(m.shape); S = np.zeros(m.shape); np.add.at(n, (i, j), 1); np.add.at(S, (i, j), bed); has = (n > 0) & m; hr = np.where(has, z - S / np.maximum(n, 1), np.nan); has &= hr > 5; s.nr = int(has.sum()); s.has = has; s.hr = hr
            if s.nr > 30:
                lr = np.log(hr[has] / np.maximum(h[has], 5)); s.k = float(np.median(lr)); h = h * np.exp(s.k)
                e = np.zeros(m.shape); e[has] = np.clip(np.log(hr[has] / np.maximum(h[has], 5)), -1.5, 1.5); s.h_model = h.copy()
                num = den = 0
                for L, wgt in ((2, 1.), (6, .05), (14, .004)): num = num + wgt * ndi.gaussian_filter(np.where(has, e, 0), L) * L * L; den = den + wgt * ndi.gaussian_filter(has.astype(float), L) * L * L
                h = h * np.exp(num / (den + .02))
        s.H16 = np.where(m, np.maximum(h, 3), 0); s.bed = np.where(m, z - s.H16, np.minimum(z, s.z24)); s.bed = np.where(m, s.bed, s.z24)

    def thick(s, t): return np.maximum(s.surf(t) - s.bed, 0) * s.m73

    @functools.cached_property
    def fields(s):
        """Per epoch: direction (unit vector), surface speeds of B1m and B1, thickness, ice mask."""
        # reference: discharge of the years 1960-1995, when the glaciers were close to balance, with the ice of about 1980; later and earlier speeds follow the thickness (power POW)
        t0 = float(np.clip(s.t80, 1975, 1992)); z, H = s.surf(t0), s.thick(t0); m = ndi.binary_opening(H > 5); q, _ = s.flux(1960, 1996, m, z); q = np.where(m, gsm(q, 3.5, m), 0); hr = gsm(H, 1.5, m); sh = hr ** 1.6
        q = np.where(m, sh * gsm(q, 5, m) / np.maximum(gsm(sh, 5, m), 1e-3), 0); ur = q / np.maximum(hr, 12) / .9; F = []
        for t in EPOCHS:
            z, H = s.surf(t), s.thick(t); m = ndi.binary_opening(H > 5); hs = gsm(H, 1.5, m); k = np.clip(gsm(hs, 3, m) / np.maximum(gsm(hr, 3, hr > 0), 8), .1, 1.6) ** POW; us = np.where(m, ur * k, 0)
            zs = np.where(m, gsm(z, 5, m), z); gy, gx = np.gradient(zs, DX); gn = np.maximum(np.hypot(gx, gy), 1e-4); e, n = np.where(m, -gx / gn, 0), np.where(m, gy / gn, 0); F.append(dict(m=m, H=hs, us=us, e=e, n=n, z=z))
        i20 = int(np.argmin(abs(EPOCHS - 2020))); u, w, v = s.its; v = np.nan_to_num(v); s.its_fast = (v > 25) & s.m16
        for f in F:
            k = np.clip(gsm(f["us"], 4, f["m"]) / np.maximum(gsm(F[i20]["us"], 4, F[i20]["m"]), .5), .3, 5.); k = np.where(F[i20]["m"], k, 1.); f["v1"] = v * k; f["e1"], f["n1"] = np.where(v > .5, u / np.maximum(v, .5), f["e"]), np.where(v > .5, w / np.maximum(v, .5), f["n"])
            nn = np.maximum(np.hypot(f["e1"], f["n1"]), 1e-3); f["e1"], f["n1"] = f["e1"] / nn, f["n1"] / nn
        return F

    @functools.cached_property
    def evolved_t(s): return np.load(OUT / f"evolue_{s.area}.npz")["t"]

    @functools.cached_property
    def evolved(s):
        """Fields of B2, the moving-surface model, in the same form."""
        q = np.load(OUT / f"evolue_{s.area}.npz"); r0, r1, k0, k1 = q["box"]; F = []
        for z, H, U in zip(q["s"], q["H"], q["U"]):
            big = lambda a, fill=0.: _put(np.full(s.m73.shape, fill, float) if np.isscalar(fill) else fill.copy(), a, r0, r1, k0, k1)
            u, v = U[0] + U[2], U[1] + U[3]; n = np.maximum(np.hypot(u, v), 1e-3); F.append(dict(m=big(H > 5) > .5, H=big(H), us=big(np.hypot(u, v)), e=big(u / n), n=big(v / n), z=big(z, s.z24)))
        return F


def _put(o, a, r0, r1, k0, k1): o[r0:r1, k0:k1] = a; return o


def check(area):
    s = Ice(area); F = s.fields; S = np.load(OUT / "stakes.npy"); r = []; i, j = ((s.y[0] + DX / 2 - S[:, 1]) // DX).astype(int), ((S[:, 0] - s.x[0] + DX / 2) // DX).astype(int); ok = (i >= 0) & (i < s.m73.shape[0]) & (j >= 0) & (j < s.m73.shape[1]); t = np.clip(S[ok, 2], 1920, 2026); k = np.array([np.argmin(abs(EPOCHS - v)) for v in t], int); I, J = i[ok], j[ok]
    st = S[ok]; g = lambda n: np.array([F[a][n][b, c] for a, b, c in zip(k, I, J)]) if len(k) else np.zeros(0)
    f20 = F[int(np.argmin(abs(EPOCHS - 2020)))]; fast = s.its_fast & f20["m"]; mm = s.m16
    print(f"{area}: map 1980s = {s.t80:.0f}, new {s.t24:.0f}; shift of balance {s.shift:+.2f} m/yr; mean balance 1960-85 {s.bmean[(s.years >= 1960) & (s.years < 1985)].mean():+.2f}, 2010-24 {s.bmean[(s.years >= 2010) & (s.years < 2025)].mean():+.2f}; F(1930,60,80,2000) {[round(float(s.F(v)), 2) for v in (1930, 1960, 1980, 2000)]}; thickness mean {s.H16[mm].mean():.0f} max {s.H16.max():.0f} m, radar cells {s.nr}, factor {np.exp(getattr(s, 'k', 0)):.2f}")
    if fast.sum() > 50: a = f20["us"][fast] / s.its[2][fast]; d = np.degrees(np.arccos(np.clip(f20["e"][fast] * f20["e1"][fast] + f20["n"][fast] * f20["n1"][fast], -1, 1))); print(f"   where the satellite map is fast (>25 m/yr, {fast.sum()} cells): B1m/satellite median {np.median(a):.2f} (10-90 %: {np.percentile(a, 10):.2f}-{np.percentile(a, 90):.2f}), direction differs {np.median(d):.0f} deg (90 %: {np.percentile(d, 90):.0f})")
    if len(k) > 5:
        v = st[:, 3]; a = g("us") / np.maximum(v, .5); b = g("v1") / np.maximum(v, .5); d = np.degrees(np.arccos(np.clip((g("e") * st[:, 4] + g("n") * st[:, 5]) / np.maximum(np.hypot(st[:, 4], st[:, 5]), .1), -1, 1))); big = v > 5; print(f"   stakes ({len(k)}, {st[:, 2].min():.0f}-{st[:, 2].max():.0f}, median {np.median(v):.0f} m/yr): B1m/stake median {np.median(a):.2f} ({np.percentile(a, 10):.2f}-{np.percentile(a, 90):.2f}), B1/stake {np.median(b):.2f}, direction {np.median(d[big]):.0f} deg")
        for t0 in (1989, 2000, 2008, 2016, 2022):
            q = (st[:, 2] >= t0) & (st[:, 2] < t0 + 8)
            if q.sum() > 8: print(f"      {t0}: n {q.sum()}, stakes {np.median(v[q]):.0f}, B1m {np.median(g('us')[q]):.0f}, B1 {np.median(g('v1')[q]):.0f} m/yr; correlation B1m {np.corrcoef(np.log(v[q] + 1), np.log(g('us')[q] + 1))[0, 1]:.2f}")
    return s


if __name__ == "__main__":
    for a in sys.argv[1:] or AREAS: check(a)
