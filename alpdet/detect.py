"""Méthode de référence sans entraînement : petits objets compacts contrastés + ombre portée.

Tout se passe sur la grille effective de 25 cm (4000 x 4000 px par carreau).
"""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
from scipy import ndimage as ndi

from .imio import excess_green, luminance

# ---------------------------------------------------------------- paramètres (pixels à 25 cm)
BG_SIGMA = 10.0          # fond local ~ 2.5 m (sigma gaussien, détecteur de couleur)
SIGMA_FLOOR = 4.0        # écart-type local minimal (niveaux de gris) pour éviter les z énormes sur neige
LOG_SIGMAS = (1.0, 1.4, 2.0, 2.8)
LOG_THR = 2.5            # réponse LoG normalisée minimale pour un germe (calibré par injection)
Z_LOW = 2.5              # seuil bas d'hystérésis pour délimiter la tache
Z_HIGH = 4.0             # la tache doit contenir au moins un pixel au-delà
MIN_LEN, MAX_LEN = 3.0, 15.0   # longueur du grand axe en px réels (0.75 - 3.75 m)
MAX_LEN_DARK = 20.0           # tache sombre = objet + son ombre (jusqu'à 5 m)
MIN_AREA = 3


BG_WIN = 31              # fenêtre de la médiane locale (px à 25 cm = 7.75 m)


def local_z(L: np.ndarray, win: int = BG_WIN) -> tuple[np.ndarray, np.ndarray]:
    """Écart au fond local, normalisé de façon robuste : (L - médiane) / (1.4826 * MAD).

    La médiane et la MAD ne sont presque pas influencées par un objet qui occupe < 10 % de la fenêtre,
    contrairement à la moyenne et à l'écart-type gaussiens (un objet de 3 m gonflait l'écart-type local
    au point de se rendre lui-même invisible).
    """
    import cv2
    L8 = np.clip(L, 0, 255).astype(np.uint8)
    med = cv2.medianBlur(L8, win).astype(np.float32)
    dev = np.clip(np.abs(L - med), 0, 255).astype(np.uint8)
    mad = cv2.medianBlur(dev, win).astype(np.float32) * 1.4826
    sd = np.maximum(mad, SIGMA_FLOOR)
    return (L - med) / sd, sd


def local_z_gauss(L: np.ndarray, sigma: float = BG_SIGMA) -> tuple[np.ndarray, np.ndarray]:
    """Version gaussienne (moyenne / écart-type) : utilisée seulement pour estimer la direction du soleil,
    où elle donne des résultats stables d'un carreau à l'autre (vérifié sur 3 carreaux x 2 années)."""
    mu = ndi.gaussian_filter(L, sigma)
    var = ndi.gaussian_filter(L * L, sigma) - mu * mu
    sd = np.sqrt(np.clip(var, 0, None))
    return (L - mu) / np.maximum(sd, SIGMA_FLOOR), sd


def log_seeds(L: np.ndarray, sd: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Extrema du LoG normalisé en échelle (taches claires > 0, sombres < 0)."""
    norm = np.maximum(sd, SIGMA_FLOOR)
    stack = np.stack([-(s * s) * ndi.gaussian_laplace(L, s) / norm for s in LOG_SIGMAS])
    idx = np.argmax(np.abs(stack), axis=0)
    resp = np.take_along_axis(stack, idx[None], 0)[0]
    # maxima locaux cherchés séparément pour chaque polarité : une tache sombre collée à une tache
    # claire plus contrastée garde ainsi son propre germe
    pos, neg = np.clip(resp, 0, None), np.clip(-resp, 0, None)
    peak = ((pos == ndi.maximum_filter(pos, size=5)) & (pos > LOG_THR)) | \
           ((neg == ndi.maximum_filter(neg, size=5)) & (neg > LOG_THR))
    ys, xs = np.nonzero(peak)
    return ys, xs, resp[ys, xs], np.asarray(LOG_SIGMAS)[idx[ys, xs]]


def _component_table(lab: np.ndarray, n: int, z: np.ndarray, rgb: np.ndarray) -> pd.DataFrame:
    """Moments et statistiques de chaque composante, vectorisés (bincount)."""
    m = lab > 0
    ids = lab[m]
    ys, xs = np.nonzero(m)
    ys = ys.astype(np.float64); xs = xs.astype(np.float64)
    nb = n + 1
    area = np.bincount(ids, minlength=nb).astype(np.float64)
    sx = np.bincount(ids, xs, nb); sy = np.bincount(ids, ys, nb)
    sxx = np.bincount(ids, xs * xs, nb); syy = np.bincount(ids, ys * ys, nb); sxy = np.bincount(ids, xs * ys, nb)
    with np.errstate(invalid="ignore", divide="ignore"):
        cx, cy = sx / area, sy / area
        vxx = sxx / area - cx * cx + 1 / 12; vyy = syy / area - cy * cy + 1 / 12; vxy = sxy / area - cx * cy
        tr, det = vxx + vyy, vxx * vyy - vxy * vxy
        disc = np.sqrt(np.clip(tr * tr / 4 - det, 0, None))
        l1, l2 = tr / 2 + disc, np.clip(tr / 2 - disc, 1e-6, None)
        major, minor = 4 * np.sqrt(l1), 4 * np.sqrt(l2)
        theta = 0.5 * np.arctan2(2 * vxy, vxx - vyy)
        zpeak = ndi.maximum(np.abs(z), lab, np.arange(nb))
        zmean = np.bincount(ids, z[m], nb) / area
        col = [np.bincount(ids, rgb[..., c][m].astype(np.float64), nb) / area for c in range(3)]
    df = pd.DataFrame(dict(comp=np.arange(nb), area=area, cx=cx, cy=cy, vxx=vxx, vyy=vyy, vxy=vxy,
                           length=major, width=minor, theta=theta, zpeak=zpeak, zmean=zmean,
                           r=col[0], g=col[1], b=col[2]))
    return df.iloc[1:].reset_index(drop=True)


def components(z: np.ndarray, rgb: np.ndarray, polarity: int, low=Z_LOW, high=Z_HIGH):
    """Composantes connexes avec hystérésis (polarité +1 = clair, -1 = sombre)."""
    zz = z * polarity
    lab, n = ndi.label(zz > low, structure=np.ones((3, 3)))
    strong = np.zeros(n + 1, bool)
    strong[np.unique(lab[zz > high])] = True
    strong[0] = False
    keep = strong[lab]
    lab = np.where(keep, lab, 0)
    # renuméroter
    uniq = np.unique(lab)
    remap = np.zeros(lab.max() + 1, np.int32)
    remap[uniq] = np.arange(len(uniq))
    lab = remap[lab]
    df = _component_table(lab, len(uniq) - 1, z, rgb)
    df["polarity"] = polarity
    return lab, df


# ---------------------------------------------------------------- direction du soleil
def estimate_shadow_direction(z: np.ndarray, rgb: np.ndarray, thr: float = 2.0) -> dict:
    """Direction des ombres portées à partir des paires « objet clair / ombre sombre » adjacentes.

    Pour chaque petite tache claire (rocher, toit, animal) touchant une tache sombre,
    le vecteur centroïde(clair) -> centroïde(sombre) pointe à l'opposé du soleil.
    On prend le mode de l'histogramme circulaire pondéré.
    """
    labB, dfB = components(z, rgb, +1, low=thr, high=thr + 1.0)
    labD, dfD = components(z, rgb, -1, low=thr, high=thr + 1.0)
    okB = (dfB.area >= 4) & (dfB.area <= 600)
    okD = (dfD.area >= 4) & (dfD.area <= 1500)
    validB = np.zeros(len(dfB) + 1, bool); validB[1:] = okB.values
    validD = np.zeros(len(dfD) + 1, bool); validD[1:] = okD.values
    dil = ndi.grey_dilation(np.where(validB[labB], labB, 0), size=(3, 3))
    touch = (dil > 0) & validD[labD]
    pairs = np.unique(np.stack([dil[touch], labD[touch]], 1), axis=0)
    if len(pairs) < 30:
        return dict(ok=False, n_pairs=int(len(pairs)))
    b, d = pairs[:, 0] - 1, pairs[:, 1] - 1
    dx = dfD.cx.values[d] - dfB.cx.values[b]
    dy = dfD.cy.values[d] - dfB.cy.values[b]
    w = np.sqrt(dfD.area.values[d]) * np.hypot(dx, dy).clip(0, 10)
    ang = np.arctan2(dy, dx)  # repère image (x vers l'est, y vers le sud)
    nb = 72
    hist, edges = np.histogram(ang, bins=nb, range=(-np.pi, np.pi), weights=w)
    hist_s = np.convolve(np.r_[hist[-3:], hist, hist[:3]], np.ones(7) / 7, "same")[3:-3]
    a0 = (edges[np.argmax(hist_s)] + edges[np.argmax(hist_s) + 1]) / 2
    near = np.abs(np.angle(np.exp(1j * (ang - a0)))) < np.radians(30)
    vec = np.sum(w[near] * np.exp(1j * ang[near]))
    a = float(np.angle(vec))
    # concentration : poids dans ±30° autour du mode / poids attendu si uniforme (60/360)
    frac = float(w[near].sum() / w.sum())
    # vecteur image (dx, dy) -> (est, nord) = (dx, -dy) -> azimut boussole = atan2(est, nord)
    east, north = math.cos(a), -math.sin(a)
    az_shadow = (math.degrees(math.atan2(east, north)) + 360) % 360
    return dict(ok=True, n_pairs=int(len(pairs)), dx=math.cos(a), dy=math.sin(a),
                shadow_azimuth_deg=round(az_shadow, 1), sun_azimuth_deg=round((az_shadow + 180) % 360, 1),
                frac_within_30deg=round(frac, 3), uniform_expectation=round(60 / 360, 3),
                median_pair_dist_px=float(np.median(np.hypot(dx, dy)[near])))


# ---------------------------------------------------------------- candidats
def _sample(img: np.ndarray, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    return ndi.map_coordinates(img, [ys, xs], order=1, mode="nearest")


def detect(rgb: np.ndarray, shadow_dir: tuple[float, float] | None) -> tuple[pd.DataFrame, dict]:
    """Candidats « petit objet compact » sur une image 25 cm. Renvoie le tableau et les cartes utiles."""
    L = luminance(rgb)
    z, sd = local_z(L)
    exg = excess_green(rgb)
    sy, sx, sresp, ssig = log_seeds(L, sd)

    rows = []
    for pol in (+1, -1):
        lab, df = components(z, rgb, pol)
        sel = (np.sign(sresp) == pol)
        cid = lab[sy[sel], sx[sel]]
        hit = cid > 0
        # meilleur germe LoG par composante
        seeds = pd.DataFrame(dict(comp=cid[hit], log_resp=np.abs(sresp[sel][hit]), log_sigma=ssig[sel][hit]))
        seeds = seeds.sort_values("log_resp", ascending=False).drop_duplicates("comp")
        df = df.merge(seeds, on="comp", how="inner")  # comp = numéro de label (1..n)
        rows.append(df)
    df = pd.concat(rows, ignore_index=True)
    # une tache sombre inclut souvent l'ombre de l'objet : on tolère un peu plus long
    maxlen = np.where(df.polarity > 0, MAX_LEN, MAX_LEN_DARK)
    df = df[(df.length >= MIN_LEN) & (df.length <= maxlen) & (df.area >= MIN_AREA)].reset_index(drop=True)

    # ------- ombre portée : contraste côté anti-soleil vs côté soleil, juste au-delà de la tache
    if shadow_dir is not None and len(df):
        dx, dy = shadow_dir
        ext = 2 * np.sqrt(np.clip(dx * dx * df.vxx + dy * dy * df.vyy + 2 * dx * dy * df.vxy, 0.25, None)).values
        ext = ext / 2  # demi-étendue le long de la direction d'ombre
        px, py = -dy, dx  # perpendiculaire
        ahead, behind = [], []
        for k in (1.0, 2.0, 3.0, 4.0):
            for p in (-1.0, 0.0, 1.0):
                o = ext + k
                ahead.append(_sample(z, df.cx.values + dx * o + px * p, df.cy.values + dy * o + py * p))
                behind.append(_sample(z, df.cx.values - dx * o + px * p, df.cy.values - dy * o + py * p))
        ahead, behind = np.mean(ahead, 0), np.mean(behind, 0)
        df["z_shadow_side"] = ahead
        df["z_sun_side"] = behind
        df["shadow_score"] = behind - ahead  # > 0 : plus sombre du côté opposé au soleil
        # alignement du grand axe avec la direction des ombres (1 = parallèle) : silhouettes debout + ombre
        df["align_shadow"] = np.abs(np.cos(df.theta.values - math.atan2(dy, dx)))
    else:
        df["z_shadow_side"] = np.nan; df["z_sun_side"] = np.nan; df["shadow_score"] = 0.0
        df["align_shadow"] = np.nan

    # ------- contexte : anneau de 1.5 à 4 m autour (végétation, texture)
    ring_exg, ring_sd = [], []
    for rad in (6, 10, 14):
        for t in np.linspace(0, 2 * np.pi, 12, endpoint=False):
            xs_, ys_ = df.cx.values + rad * np.cos(t), df.cy.values + rad * np.sin(t)
            ring_exg.append(_sample(exg, xs_, ys_)); ring_sd.append(_sample(sd, xs_, ys_))
    df["ring_exg"] = np.median(ring_exg, 0)
    df["ring_sd"] = np.median(ring_sd, 0)
    df["blob_exg"] = excess_green(df[["r", "g", "b"]].values[None].clip(0, 255).astype(np.uint8))[0]
    rgbv = df[["r", "g", "b"]].values
    df["saturation"] = (rgbv.max(1) - rgbv.min(1)) / (rgbv.max(1) + 1)
    df["elong"] = df.length / df.width.clip(0.5)

    # ------- voisinage : densité de candidats de même polarité dans 10 m
    from scipy.spatial import cKDTree
    tree = cKDTree(df[["cx", "cy"]].values)
    df["n_within_10m"] = [len(v) - 1 for v in tree.query_ball_point(df[["cx", "cy"]].values, r=40)]

    df["score_blob"] = heuristic_score(df)
    maps = dict(z=z, sd=sd, exg=exg)
    return df, maps


def heuristic_score(df: pd.DataFrame) -> np.ndarray:
    """Score heuristique (sans apprentissage) dans [0, 1]. Pondérations choisies à la main, voir REPORT.md.

    Tache claire : bonus si une zone sombre la jouxte côté anti-soleil (ombre portée).
    Tache sombre : pénalité si un objet clair la jouxte côté soleil (c'est alors l'ombre d'un rocher).
    """
    s_contrast = np.clip((df.zpeak - Z_HIGH) / 5.0, 0, 1)
    bright = df.polarity.values > 0
    s_shadow = np.where(bright, np.clip(df.shadow_score / 3.0, 0, 1),
                        0.5 * (1 - np.clip(df.z_sun_side.fillna(0) / 2.0, 0, 1)))
    s_veg = np.clip((df.ring_exg + 0.02) / 0.08, 0, 1)
    s_smooth = np.clip(1 - (df.ring_sd - 6) / 20, 0, 1)
    s_shape = np.where((df.length >= 4) & (df.length <= 12) & (df.elong <= 5), 1.0, 0.6)
    s_notgreen = np.where(df.blob_exg > 0.03, 0.3, 1.0)  # une tache verte (couronne d'arbre, herbe) n'est pas un animal
    return ((0.3 + 0.7 * s_contrast) * (0.3 + 0.7 * s_shadow) * (0.25 + 0.75 * s_veg) * (0.4 + 0.6 * s_smooth)
            * s_shape * s_notgreen)


# ---------------------------------------------------------------- détecteur de couleur (pour l'étape suivante)
def chroma_deviation(rgb: np.ndarray, sd_floor: float = 2.0):
    """Écart de chrominance (a*, b* de Lab, OpenCV 8 bits) au fond local médian, normalisé par le MAD local.

    Renvoie (d, a8, b8, ma, mb) : d sans unité, a8/b8 la chrominance (uint8, 128 = neutre),
    ma/mb la chrominance du fond (médiane 31 px).
    """
    import cv2
    lab = cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)
    a8, b8 = np.ascontiguousarray(lab[..., 1]), np.ascontiguousarray(lab[..., 2])
    # fond robuste (médianes) : un objet coloré de 3 m ne doit pas gonfler sa propre normalisation
    ma, mb = cv2.medianBlur(a8, BG_WIN).astype(np.float32), cv2.medianBlur(b8, BG_WIN).astype(np.float32)
    dist = np.hypot(a8.astype(np.float32) - ma, b8.astype(np.float32) - mb)
    scale = cv2.medianBlur(np.clip(dist, 0, 255).astype(np.uint8), BG_WIN).astype(np.float32) * 1.4826
    return dist / np.maximum(scale, sd_floor), a8, b8, ma, mb


def color_anomaly_candidates(rgb: np.ndarray, sigma: float = BG_SIGMA, low: float = 5.0, high: float = 8.0,
                             sd_floor: float = 2.0, return_maps: bool = False):
    """Petites taches dont la chrominance (a*, b* de Lab) s'écarte du fond local.

    Insensible à la luminance : vise le matériel rouge / orange / bleu qui peut avoir la même
    clarté que la moraine ou la glace.
    """
    d, a8, b8, ma, mb = chroma_deviation(rgb, sd_floor)
    lab, df = components(d, rgb, +1, low=low, high=high)
    keep = (df.area >= 2) & (df.length <= MAX_LEN)
    df = df[keep].reset_index(drop=True)
    df["source"] = "couleur"
    if return_maps:
        return df, lab, (d, a8, b8, ma, mb)
    return df
