"""Test d'injection : objets synthétiques insérés dans de vraies images à 25 cm, puis détection.

Mesure la taille minimale détectable (taux de détection >= 90 %) selon la couleur et le fond.
Chaîne simulée : rendu sur-échantillonné -> intégration pixel 25 cm + flou optique -> ré-échantillonnage
10 cm -> compression JPEG -> retour à 25 cm -> détecteur. Les objets sont des ellipses idéales avec ombre :
c'est donc une borne optimiste (un vrai animal a des bords moins francs et une couleur moins uniforme).
"""
from __future__ import annotations

import argparse
import json
import math

import cv2
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from .detect import color_anomaly_candidates, detect
from .imio import read_rgb, to_effective
from .tiles import LEGACY_DIR, ROOT, Tile

COLORS = {  # RGB approximatifs vus d'avion
    "blanc (mouton)": (215, 212, 200),
    "brun (chamois/bouquetin)": (130, 100, 70),
    "noir (vache d'Hérens)": (40, 36, 32),
    "rouge": (190, 35, 30),
    "orange": (235, 120, 25),
    "bleu": (30, 60, 170),
}
LENGTHS_M = [0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0]
BACKGROUNDS = {  # (année, E, N, fenêtre en px 25 cm : x0, y0, x1, y1)
    "prairie": (2023, 2624, 1092, (800, 1200, 2400, 2800)),
    "alpage (Riffelberg)": (2023, 2625, 1092, (1200, 1600, 2800, 3200)),
    "moraine": (2023, 2625, 1091, (0, 1000, 1600, 2600)),
    "glacier": (2023, 2625, 1090, (0, 1000, 1600, 2600)),
}
SS = 10  # sur-échantillonnage du rendu


def _load_bg(name: str) -> np.ndarray:
    y, e, n, (x0, y0, x1, y1) = BACKGROUNDS[name]
    p = Tile(y, e, n).path
    if not p.exists():
        p = LEGACY_DIR / f"swissimage_{y}_{e}-{n}.tif"
    rgb10, _ = read_rgb(p)
    return to_effective(rgb10)[y0:y1, x0:x1].copy()


def render(bg25: np.ndarray, objs: pd.DataFrame, shadow_dir, sun_elev_deg=55.0, psf_sigma=0.55) -> np.ndarray:
    """Insère les objets (ellipses + ombre portée) dans l'image 25 cm. Rendu par fenêtre sur-échantillonnée."""
    out = bg25.astype(np.float32).copy()
    dx, dy = shadow_dir
    for o in objs.itertuples():
        L, W, H = o.length_px, o.width_px, o.height_m / 0.25
        sh_len = H / math.tan(math.radians(sun_elev_deg))
        half = int(math.ceil(L / 2 + sh_len + 4))
        cx, cy = int(round(o.cx)), int(round(o.cy))
        x0, y0 = cx - half, cy - half
        size = 2 * half + 1
        hi = size * SS
        obj = np.zeros((hi, hi), np.uint8)
        shd = np.zeros((hi, hi), np.uint8)
        c = ((o.cx - x0 + 0.5) * SS, (o.cy - y0 + 0.5) * SS)
        ang = math.degrees(o.theta)
        axes = (max(1, int(L * SS / 2)), max(1, int(W * SS / 2)))
        # ombre : même ellipse étirée, décalée dans la direction anti-soleil
        sc = (c[0] + dx * sh_len * SS * 0.6, c[1] + dy * sh_len * SS * 0.6)
        cv2.ellipse(shd, (int(sc[0]), int(sc[1])), (axes[0], axes[1]), ang, 0, 360, 255, -1)
        cv2.ellipse(shd, (int(c[0] + dx * sh_len * SS), int(c[1] + dy * sh_len * SS)), (axes[1], axes[1]), 0, 0, 360, 255, -1)
        cv2.ellipse(obj, (int(c[0]), int(c[1])), axes, ang, 0, 360, 255, -1)
        fo = cv2.resize(obj.astype(np.float32) / 255, (size, size), interpolation=cv2.INTER_AREA)
        fs = cv2.resize(shd.astype(np.float32) / 255, (size, size), interpolation=cv2.INTER_AREA)
        fs = np.clip(fs - fo, 0, 1)
        fo = cv2.GaussianBlur(fo, (0, 0), psf_sigma)
        fs = cv2.GaussianBlur(fs, (0, 0), psf_sigma)
        patch = out[y0:y0 + size, x0:x0 + size]
        col = np.array(o.rgb, np.float32)
        patch[:] = patch * (1 - 0.55 * fs[..., None])            # ombre : ~45 % de lumière résiduelle
        patch[:] = patch * (1 - fo[..., None]) + col * fo[..., None]
    return np.clip(out, 0, 255).astype(np.uint8)


def degrade(img25: np.ndarray, jpeg_q=85) -> np.ndarray:
    """25 cm -> grille 10 cm (cubique) -> JPEG -> retour à 25 cm, comme la chaîne SWISSIMAGE + notre lecture."""
    h, w = img25.shape[:2]
    up = cv2.resize(img25, (int(w * 2.5), int(h * 2.5)), interpolation=cv2.INTER_CUBIC)
    ok, buf = cv2.imencode(".jpg", up[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, jpeg_q])
    up = cv2.imdecode(buf, cv2.IMREAD_COLOR)[..., ::-1]
    return to_effective(up)


def run(seed=0, spacing=48, shadow_dir=(-0.315, -0.949)) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for bg_name in BACKGROUNDS:
        bg = _load_bg(bg_name)
        h, w = bg.shape[:2]
        base = degrade(bg)
        det0, _ = detect(base, shadow_dir)
        col0 = color_anomaly_candidates(base)
        for rep in range(2):
            ys, xs = np.mgrid[spacing:h - spacing:spacing, spacing:w - spacing:spacing]
            n = ys.size
            objs = pd.DataFrame(dict(cx=xs.ravel() + rng.uniform(-6, 6, n), cy=ys.ravel() + rng.uniform(-6, 6, n)))
            objs["color"] = rng.choice(list(COLORS), n)
            objs["length_m"] = rng.choice(LENGTHS_M, n)
            objs["rgb"] = [COLORS[c] for c in objs.color]
            objs["length_px"] = objs.length_m / 0.25
            objs["width_px"] = objs.length_px / 2.4
            objs["height_m"] = np.clip(objs.length_m * 0.6, 0.15, 1.5)  # objet bas : ~60 % de sa longueur
            objs["theta"] = rng.uniform(0, np.pi, n)
            img = degrade(render(bg, objs, shadow_dir))
            det, _ = detect(img, shadow_dir)
            col = color_anomaly_candidates(img)
            for name, d, d0 in (("blob", det, det0), ("couleur", col, col0)):
                if len(d):
                    dist, _ = cKDTree(d[["cx", "cy"]].values).query(objs[["cx", "cy"]].values, k=1)
                else:
                    dist = np.full(n, np.inf)
                tol = np.maximum(2.0, objs.length_px / 2)
                r = objs[["color", "length_m"]].copy()
                r["detected"] = dist <= tol
                r["detector"], r["background"], r["rep"] = name, bg_name, rep
                # faux positifs du détecteur sur le fond sans injection, par hectare
                r["fp_per_ha_background"] = len(d0) / (h * w * 0.0625 / 10000)
                rows.append(r)
    return pd.concat(rows, ignore_index=True)


def summarize(res: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    rate = res.groupby(["detector", "background", "color", "length_m"]).detected.mean().unstack("length_m")
    def min_len(row):
        ok = [l for l in row.index if row[l] >= 0.9]
        # plus petite taille à partir de laquelle toutes les tailles supérieures sont >= 90 %
        for l in sorted(row.index):
            if all(row[m] >= 0.9 for m in row.index if m >= l):
                return l
        return np.nan
    mins = rate.apply(min_len, axis=1).rename("taille_min_90pct_m").to_frame()
    return rate, mins


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "outputs" / "injection_test.csv"))
    a = ap.parse_args()
    res = run()
    res.to_csv(a.out, index=False)
    rate, mins = summarize(res)
    pd.set_option("display.width", 200)
    print((rate * 100).round(0).to_string())
    print(mins.to_string())
    fp = res.groupby(["detector", "background"]).fp_per_ha_background.first()
    print("Candidats par hectare sur fond sans objet injecté :\n", fp.round(0).to_string())
    (ROOT / "outputs" / "injection_summary.json").write_text(json.dumps(dict(
        rate={f"{k[0]}|{k[1]}|{k[2]}": {str(l): round(float(v), 3) for l, v in row.items()} for k, row in rate.iterrows()},
        min_len={f"{k[0]}|{k[1]}|{k[2]}": (None if pd.isna(v) else float(v)) for k, v in mins.taille_min_90pct_m.items()},
        fp_per_ha={f"{k[0]}|{k[1]}": round(float(v), 1) for k, v in fp.items()}), indent=1, ensure_ascii=False))
