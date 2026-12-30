"""Where could a body lost at a given place and day be at a given later day? Monte Carlo over the loss map and over the measured errors of the ice model.

    cloud(ice, E, N, t0, depth, times, method="B1m", n=...)  ->  positions, state and first day at the surface
State at a time: 0 = in the ice, 1 = at the surface of the ice, 2 = on ground the ice has left (stays there).
"""
import numpy as np
from .grids import DX
from .model import EPOCHS

# errors of the ice model, from the comparison with stakes and satellite speeds and with the ETH thickness maps (see validation/RULES.md)
ERR = dict(speed=.3, speed_local=.35, turn=9., balance=.4, thick=.3, slide=(.3, .8), waves=10, length=1200.)


def bil(a, i, j):
    i0, j0 = np.clip(i.astype(int), 0, a.shape[-2] - 2), np.clip(j.astype(int), 0, a.shape[-1] - 2); f, g = np.clip(i - i0, 0, 1), np.clip(j - j0, 0, 1)
    return (a[..., i0, j0] * (1 - f) + a[..., i0 + 1, j0] * f) * (1 - g) + (a[..., i0, j0 + 1] * (1 - f) + a[..., i0 + 1, j0 + 1] * f) * g


class Noise:
    """A smooth random field per realisation (sum of plane waves), mean 0, spread 1."""
    def __init__(s, rng, nr, k, length): a = rng.uniform(0, 2 * np.pi, (nr, k)); q = np.abs(rng.normal(size=(nr, k))) / length + .2 / length; s.kx, s.ky, s.p = q * np.cos(a), q * np.sin(a), rng.uniform(0, 2 * np.pi, (nr, k)); s.f = (2 / k) ** .5
    def __call__(s, r, x, y): return s.f * np.cos(s.kx[r] * x[:, None] + s.ky[r] * y[:, None] + s.p[r]).sum(1)


def cloud(ice, E, N, t0, depth, times, method="B1m", reals=300, seed=0, err=ERR, dt=.25, keep_path=False, state0=None):
    """E, N, t0, depth: arrays (one per particle); times: days asked for (years, increasing)."""
    rng = np.random.default_rng(seed); n = len(E); R = np.arange(n) % reals; times = np.atleast_1d(np.asarray(times, float)); x, y = np.array(E, float), np.array(N, float); t0 = np.broadcast_to(np.asarray(t0, float), n).copy(); F = ice.fields if method in ("B1", "B1m") else ice.evolved
    ep = EPOCHS if method in ("B1", "B1m") else ice.evolved_t; stack = lambda k: np.array([f[k] for f in F], np.float32); U, X1, Y1 = (stack(k) for k in (("v1", "e1", "n1") if method == "B1" else ("us", "e", "n"))); H, Z, M = stack("H"), stack("z"), stack("m").astype(np.float32)
    from scipy.ndimage import gaussian_filter
    sm = [gaussian_filter(a, 1.5) for a in M]; g_ = [np.gradient(a) for a in sm]; GX, GY = np.array([b for _, b in g_], np.float32), np.array([-a for a, _ in g_], np.float32); SL = np.hypot(*np.gradient(gaussian_filter(ice.z24, 1.), DX))
    ks = np.exp(err["speed"] * rng.normal(size=reals))[R]; kl = Noise(rng, reals, err["waves"], err["length"]); tn = Noise(rng, reals, err["waves"], err["length"]); kb = (err["balance"] * rng.normal(size=reals))[R]; kh = np.exp(err["thick"] * rng.normal(size=reals))[R]; sb = rng.uniform(*err["slide"], size=reals)[R]
    at = lambda T, i, j, k0, w: bil(T, i, j)[k0, np.arange(len(i))] * (1 - w) + bil(T, i, j)[k0 + 1, np.arange(len(i))] * w
    def at(T, i, j, k0, w):
        i0, j0 = np.clip(i.astype(int), 0, T.shape[1] - 2), np.clip(j.astype(int), 0, T.shape[2] - 2); f, g = np.clip(i - i0, 0, 1), np.clip(j - j0, 0, 1); o = 0
        for a, wa in ((k0, 1 - w), (k0 + 1, w)): o = o + wa * ((T[a, i0, j0] * (1 - f) + T[a, i0 + 1, j0] * f) * (1 - g) + (T[a, i0, j0 + 1] * (1 - f) + T[a, i0 + 1, j0 + 1] * f) * g)
        return o
    r = None; first = np.full(n, np.nan); state = np.zeros(n, int); out = []; path = []; t = t0.min(); t = np.floor(t * 4) / 4; started = np.zeros(n, bool); r = np.ones(n); dep = np.asarray(depth, float) * np.ones(n); ground = np.zeros(n, bool); q = 0; end = times[-1]
    while q < len(times):
        while q < len(times) and times[q] <= t + 1e-9: out.append(dict(t=times[q], x=x.copy(), y=y.copy(), state=np.where(~started, -1, np.where(ground, 2, state)), depth=np.where(started, (1 - r), 0))); q += 1
        if q >= len(times): break
        i, j = (ice.y[0] - y) / DX, (x - ice.x[0]) / DX; k = np.interp(t, ep, np.arange(len(ep))); k0 = min(int(k), len(ep) - 2); w = k - k0
        h, m, z = at(H, i, j, k0, w) * kh, at(M, i, j, k0, w), at(Z, i, j, k0, w); new = (~started) & (t0 <= t + dt); r[new] = 1 - np.clip(dep[new] / np.maximum(h[new], 5), 0, .9); started |= new; go = started & ~ground
        if state0 is not None: pass
        off = go & ((m < .35) | (h < 4)); lost = off & (t > t0 + .5); ground |= lost; first[lost & np.isnan(first)] = t; go &= ~off
        us = at(U, i, j, k0, w) * ks * np.exp(err["speed_local"] * kl(R, x, y)); ce, cn = at(X1, i, j, k0, w), at(Y1, i, j, k0, w); a = np.radians(err["turn"]) * tn(R, x, y); c = np.maximum(np.hypot(ce, cn), 1e-3); ce, cn = ce / c, cn / c; e2, n2 = ce * np.cos(a) - cn * np.sin(a), ce * np.sin(a) + cn * np.cos(a)
        prof = sb + (1 - sb) * (1 - (1 - r) ** 4); mean = sb + (1 - sb) * .8; psi = (sb * r + (1 - sb) * (r - (1 - (1 - r) ** 5) / 5)) / mean; psi1 = psi
        i1, j1 = i.astype(int).clip(0, ice.sh.shape[0] - 1), j.astype(int).clip(0, ice.sh.shape[1] - 1); b = ice.bal(t + dt, None, z, ice.sh[i1, j1]) if False else ice.bal(np.full(n, t + dt), z, ice.sh[i1, j1]); b = b + kb
        dr = -psi1 * b / np.maximum(h, 5) * dt; r = np.where(go, np.minimum(r + dr, 1.), r); r = np.maximum(r, .01); up = go & (r >= 1 - .25 / np.maximum(h, 5)) & (t > t0 + .9) & (b < 0); first[up & np.isnan(first)] = t + dt; state = np.where(go, np.where(up | ((state == 1) & (r >= 1 - .25 / np.maximum(h, 5))), 1, 0), state)
        vx, vy = us * prof * e2 * dt, us * prof * n2 * dt; m2 = at(M, (ice.y[0] - y - vy) / DX, (x + vx - ice.x[0]) / DX, k0, w); wall = go & (m2 < .35)
        if wall.any():   # ice does not flow into rock: slide along the edge; only over a steep front (steeper than 37 degrees) it breaks off and falls
            q_ = np.flatnonzero(wall); ga, gb = at(GX, i[q_], j[q_], k0, w), at(GY, i[q_], j[q_], k0, w); c = np.maximum(np.hypot(ga, gb), 1e-6); ga, gb = ga / c, gb / c; out_ = vx[q_] * ga + vy[q_] * gb; sp = np.maximum(np.hypot(vx[q_], vy[q_]), 1e-6); cliff = (out_ < -.7 * sp) & (bil(SL, i[q_], j[q_]) > .75); a_, b_ = vx[q_] - np.minimum(out_, 0) * ga, vy[q_] - np.minimum(out_, 0) * gb; m3 = at(M, (ice.y[0] - y[q_] - b_) / DX, (x[q_] + a_ - ice.x[0]) / DX, k0, w); ok = m3 >= .35; vx[q_] = np.where(cliff, vx[q_], np.where(ok, a_, 0)); vy[q_] = np.where(cliff, vy[q_], np.where(ok, b_, 0))
        x = np.where(go, x + vx, x); y = np.where(go, y + vy, y); t += dt
        if keep_path and abs(t - round(t)) < 1e-6: path.append((t, x.copy(), y.copy(), r.copy(), h.copy(), np.where(ground, 2, state)))
    return dict(at=out, first=first, real=R, path=path)


def density(ice, x, y, w=None, s=1.5):
    """Probability per cell from points (weights w), smoothed over s cells."""
    from scipy.ndimage import gaussian_filter
    i, j = np.round((ice.y[0] - y) / DX).astype(int), np.round((x - ice.x[0]) / DX).astype(int); ok = (i >= 0) & (j >= 0) & (i < ice.m73.shape[0]) & (j < ice.m73.shape[1]); d = np.zeros(ice.m73.shape); w = np.ones(len(x)) if w is None else w; np.add.at(d, (i[ok], j[ok]), w[ok]); return gaussian_filter(d, s) / max(w.sum(), 1e-9)


def zone(d, share):
    """Smallest set of cells holding this share of the probability in d."""
    v = np.sort(d.ravel())[::-1]; c = np.cumsum(v); return d >= v[np.searchsorted(c, share * c[-1])]
