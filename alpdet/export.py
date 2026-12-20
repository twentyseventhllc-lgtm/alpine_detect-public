"""Assemblage : identifiants, detections.csv, vignettes, file d'étiquetage, galerie."""
from __future__ import annotations

import html
import json
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .chips import crop
from .detect import heuristic_score
from .imio import FACTOR
from .process import MARGIN10, WORK, read_with_margin
from .tiles import ROOT, Tile, map_geo_admin_url

OUT = ROOT / "outputs"
CHIPS = WORK / "chips"
LABELS = ROOT / "labels" / "labels.csv"
BLOB_DET_THR = 0.60  # score heuristique minimal pour qu'un candidat « blob » entre dans detections.csv (~1 % des candidats)
COLOUR_TARGET = ("rouge", "orange", "bleu")  # teintes du détecteur couleur qui entrent dans detections.csv
OTHER_YEAR_SOURCES = ("changement", "couleur")  # sources dont la vignette montre aussi l'autre année

DET_COLS = ["id", "year", "tile", "x_px", "y_px", "E", "N", "lat", "lon", "score", "source"]


def _ids(df: pd.DataFrame, letter: str) -> pd.Series:
    return (df.year.astype(int).astype(str) + "_" + df.tile + "_" + letter
            + df.x_px.round().astype(int).astype(str).str.zfill(4) + "x"
            + df.y_px.round().astype(int).astype(str).str.zfill(4))


def primary_changes(c: pd.DataFrame, r_px: float = 4.0) -> pd.DataFrame:
    """Avec 3 années, un même objet apparaît dans plusieurs paires (ex. 2023 contre 2020 et contre 2017).
    On garde une ligne par objet : celle de la paire avec l'autre année la plus récente (c'est la paire
    2020-2023 historique, donc les identifiants déjà en file d'étiquetage ne changent pas), sinon la ligne seule."""
    from scipy.spatial import cKDTree
    if "absent_in" not in c.columns:
        return c
    keep = np.zeros(len(c), bool)
    for (y, pol), g in c.groupby(["year", "polarity"]):
        pref_o = g.other_year.max()
        pref = (g.other_year == pref_o).values
        keep[np.flatnonzero(c.index.isin(g.index[pref]))] = True
        rest = g[~pref]
        if len(rest):
            if pref.any():
                dist, _ = cKDTree(g.loc[pref, ["cx", "cy"]].values).query(rest[["cx", "cy"]].values)
                rest = rest[dist > r_px]
            # parmi les lignes restantes (autres paires), une seule par objet
            if len(rest) > 1:
                pairs = cKDTree(rest[["cx", "cy"]].values).query_pairs(r_px, output_type="ndarray")
                drop = {rest.index[j] for i, j in pairs}
                rest = rest[~rest.index.isin(drop)]
            keep[np.flatnonzero(c.index.isin(rest.index))] = True
    return c[keep]


def load_candidates(tiles: list[str] | None = None) -> pd.DataFrame:
    """Tous les candidats (blob + changement) de work/tiles/*, avec id, source, score."""
    parts = []
    for d in sorted((WORK / "tiles").iterdir()):
        if tiles and d.name not in tiles:
            continue
        if (d / "blobs.csv").exists():
            b = pd.read_csv(d / "blobs.csv")
            b["score_blob"] = heuristic_score(b)  # recalculé : la formule peut évoluer sans retraiter les images
            b["source"], b["score"], b["id"] = "blob", b.score_blob, _ids(b, "b")
            parts.append(b)
        if (d / "changes.csv").exists() and (d / "changes.csv").stat().st_size > 10:
            c = pd.read_csv(d / "changes.csv")
            if len(c):
                c = primary_changes(c)
                c["source"], c["score"], c["id"] = "changement", c.score_change, _ids(c, "c")
                parts.append(c)
        if (d / "colour.csv").exists() and (d / "colour.csv").stat().st_size > 10:
            k = pd.read_csv(d / "colour.csv")
            if len(k):
                # score = saturation de la couleur (chroma / 60, plafonnée à 1) : un ordre de tri, pas une probabilité
                k["source"], k["score"], k["id"] = "couleur", np.clip(k.chroma / 60.0, 0, 1), _ids(k, "o")
                parts.append(k)
    df = pd.concat(parts, ignore_index=True)
    return df.drop_duplicates("id").reset_index(drop=True)


def select_detections(cand: pd.DataFrame, clf: pd.DataFrame | None = None) -> pd.DataFrame:
    keep = cand[(cand.source == "changement") | ((cand.source == "blob") & (cand.score >= BLOB_DET_THR))
                | ((cand.source == "couleur") & cand.get("colour", pd.Series(index=cand.index, dtype=object)).isin(COLOUR_TARGET))]
    det = keep.copy()
    if clf is not None and len(clf):
        det = pd.concat([det, clf], ignore_index=True)
    return det


# ---------------------------------------------------------------- vignettes
def _label(img: np.ndarray, text: str, colour=(255, 255, 255)) -> np.ndarray:
    img = img.copy()
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(img, text, (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, colour, 2, cv2.LINE_AA)
    return img


def _strip(img_year: np.ndarray, panels: list, x10: float, y10: float, year: int | None = None) -> np.ndarray:
    """Bandeau : contexte 256 px (25,6 m, repère magenta) de l'année du candidat | zoom x2,7 (9,6 m) pour chaque
    année de `panels` [(année, image)], l'année du candidat écrite en magenta."""
    ox, oy = x10 + MARGIN10, y10 + MARGIN10
    ctx = crop(img_year, ox, oy, 256).copy()
    m = 128
    for (a, b) in (((m - 34, m), (m - 22, m)), ((m + 22, m), (m + 34, m)), ((m, m - 34), (m, m - 22)), ((m, m + 22), (m, m + 34))):
        cv2.line(ctx, a, b, (255, 0, 255), 2)
    parts = [_label(ctx, f"{year} contexte", (255, 0, 255)) if year else ctx]
    for y, im in panels:
        z = cv2.resize(crop(im, ox, oy, 96), (256, 256), interpolation=cv2.INTER_CUBIC)
        parts.append(_label(z, str(y), (255, 0, 255) if y == year else (255, 255, 255)) if y else z)
    sep = np.full((256, 4, 3), 255, np.uint8)
    out = parts[0]
    for p_ in parts[1:]:
        out = np.hstack([out, sep, p_])
    return out


def tile_years(tile: str) -> list[int]:
    """Années disponibles sur disque pour ce carreau."""
    e, n = map(int, tile.split("-"))
    ys = [int(d.name) for d in (ROOT / "data" / "raw").iterdir() if d.is_dir() and d.name.isdigit()]
    return sorted(y for y in ys if Tile(y, e, n).path.exists())


def make_chips(items: pd.DataFrame, overwrite: bool = False) -> None:
    """Écrit work/chips/<id>.jpg pour chaque ligne : contexte + zoom de chaque année disponible."""
    CHIPS.mkdir(parents=True, exist_ok=True)
    todo = items if overwrite else items[[not (CHIPS / f"{i}.jpg").exists() for i in items.id]]
    if not len(todo):
        return
    for tile, rows in todo.groupby("tile"):   # on ne garde en mémoire que les images du carreau en cours
        e, n = map(int, tile.split("-"))
        imgs = {y: read_with_margin(Tile(y, e, n))[0] for y in tile_years(tile)}
        panels = sorted(imgs.items())
        for r in rows.itertuples():
            strip = _strip(imgs[int(r.year)], panels, r.x_px, r.y_px, int(r.year))
            cv2.imwrite(str(CHIPS / f"{r.id}.jpg"), strip[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
        del imgs, panels


def cls_chips(items: pd.DataFrame, size: int = 64) -> np.ndarray:
    """Vignettes 64x64 (grille 10 cm, 6.4 m) pour le classifieur, dans l'ordre de `items`."""
    out = np.zeros((len(items), size, size, 3), np.uint8)
    pos = {i: k for k, i in enumerate(items.index)}
    for (tile, year), g in items.groupby(["tile", "year"]):
        e, n = map(int, tile.split("-"))
        a = read_with_margin(Tile(int(year), e, n))[0]
        for r in g.itertuples():
            out[pos[r.Index]] = crop(a, r.x_px + MARGIN10, r.y_px + MARGIN10, size)
    return out


# ---------------------------------------------------------------- file d'étiquetage
SHEEP_LIKE = dict(ring_exg_min=0.03, saturation_max=0.25, length=(3, 8), shadow_min=0.5)


def sheep_like_changes(cand: pd.DataFrame) -> pd.DataFrame:
    """Changements « de type mouton » : tache claire peu saturée de 0,75-2 m, ombre côté anti-soleil,
    entourée de végétation, présente une seule année."""
    c = cand[cand.source == "changement"]
    k = SHEEP_LIKE
    return c[(c.polarity > 0) & (c.ring_exg > k["ring_exg_min"]) & (c.saturation < k["saturation_max"])
             & c.length.between(*k["length"]) & (c.shadow_score > k["shadow_min"])]


def herd_hotspots(cand: pd.DataFrame, radius_m: float = 20.0, min_size: int = 3) -> pd.DataFrame:
    """Grappes d'au moins `min_size` changements de type mouton liés de proche en proche (< 20 m) : troupeaux probables."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    s = sheep_like_changes(cand)
    out = []
    for y, g in s.groupby("year"):
        pts = g[["E", "N"]].values
        pairs = cKDTree(pts).query_pairs(radius_m, output_type="ndarray")
        if not len(pairs):
            continue
        n = len(pts)
        lab = connected_components(coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)),
                                   directed=False)[1]
        size = np.bincount(lab)[lab]
        out.append(g.assign(cluster_size=size, cluster=[f"{y}_{l}" for l in lab])[size >= min_size])
    return (pd.concat(out).sort_values(["cluster_size", "zpeak"], ascending=False) if out else s.iloc[:0])


def colour_queue_items(cand: pd.DataFrame, n_blue: int = 80, n_warm: int = 60, seed: int = 0) -> pd.DataFrame:
    """Candidats couleur à étiqueter : tous les rouges et orange, et un tirage au hasard de bleus."""
    k = cand[(cand.source == "couleur")] if "colour" in cand.columns else cand.iloc[:0]
    if not len(k):
        return k
    # rouges et orange : tous, sauf au-delà de n_warm par année et par teinte (2017 : des centaines de mélèzes
    # jaunis en automne), où l'on tire au hasard, ce qui garde une estimation de précision non biaisée
    ro = k[k.colour.isin(["rouge", "orange"])]
    ro = pd.concat([g.sample(min(n_warm, len(g)), random_state=seed) for _, g in ro.groupby(["year", "colour"])]) if len(ro) else ro
    bl = k[k.colour == "bleu"]
    return pd.concat([ro.assign(queue="couleur_" + ro.colour),
                      bl.sample(min(n_blue, len(bl)), random_state=seed).assign(queue="couleur_bleu_aleatoire")])


def year_queue_items(cand: pd.DataFrame, year: int, seed: int = 5) -> pd.DataFrame:
    """Candidats d'une année ajoutée après coup (ex. 2017) : même logique que la file d'origine, en plus petit,
    en privilégiant les objets présents une seule année."""
    c = cand[(cand.year == year)]
    ch = c[c.source == "changement"]
    one = ch[ch.single_year] if "single_year" in ch.columns else ch
    b = c[c.source == "blob"]
    sl = sheep_like_changes(c)
    hh = herd_hotspots(c)
    parts = [
        one.nlargest(60, "score").assign(queue=f"une_seule_annee_top_{year}"),
        one.sample(min(40, len(one)), random_state=seed).assign(queue=f"une_seule_annee_aleatoire_{year}"),
        sl.nlargest(50, "zpeak").assign(queue=f"changement_type_mouton_{year}"),
        hh.head(40).assign(queue=f"grappe_qui_change_{year}"),
        b.nlargest(40, "score").assign(queue=f"blob_top_{year}"),
        b.sample(min(30, len(b)), random_state=seed).assign(queue=f"blob_aleatoire_{year}"),
    ]
    return pd.concat(parts).drop_duplicates("id")  # la couleur passe par colour_queue_items


def append_to_queue(new: pd.DataFrame, seed: int = 1) -> int:
    """Ajoute à la fin de la file existante les candidats absents (l'ordre et les étiquettes déjà posées restent)."""
    qfile = WORK / "label" / "candidates.json"
    old = json.loads(qfile.read_text()) if qfile.exists() else []
    have = {d["id"] for d in old}
    add = new[~new.id.isin(have)].drop_duplicates("id")
    if not len(add):
        return 0
    add = add.iloc[np.random.default_rng(seed).permutation(len(add))]
    make_chips(add)
    write_label_page(pd.concat([pd.DataFrame(old), add], ignore_index=True), items_ready=old)
    return len(add)


def build_label_queue(cand: pd.DataFrame, n_top_blob=80, n_rand_blob=60, n_top_change=80, n_rand_change=40,
                      n_herd=80, n_sheep_like=100, seed=0) -> pd.DataFrame:
    """Mélange : meilleurs scores (pour trouver des animaux) + tirages aléatoires (pour une estimation non biaisée)."""
    rng = np.random.default_rng(seed)
    b, c = cand[cand.source == "blob"], cand[cand.source == "changement"]
    parts = [
        b.nlargest(n_top_blob, "score").assign(queue="blob_top"),
        b.sample(min(n_rand_blob, len(b)), random_state=seed).assign(queue="blob_aleatoire"),
        c.nlargest(n_top_change, "score").assign(queue="changement_top"),
        c.sample(min(n_rand_change, len(c)), random_state=seed + 1).assign(queue="changement_aleatoire"),
        herd_hotspots(cand).head(n_herd).assign(queue="grappe_qui_change"),
        sheep_like_changes(cand).nlargest(n_sheep_like, "zpeak").assign(queue="changement_type_mouton"),
        colour_queue_items(cand, seed=seed),
    ]
    q = pd.concat(parts).drop_duplicates("id")
    q = q.iloc[rng.permutation(len(q))].reset_index(drop=True)
    q["order"] = np.arange(len(q))
    return q


def write_label_page(queue: pd.DataFrame, items_ready: list | None = None) -> Path:
    """Écrit candidates.json + index.html. `items_ready` : entrées déjà au bon format, gardées telles quelles en tête."""
    d = WORK / "label"
    d.mkdir(parents=True, exist_ok=True)
    items = list(items_ready or [])
    rows = queue.iloc[len(items):]
    items += [dict(id=r.id, year=int(r.year), tile=r.tile, source=r.source, queue=r.queue,
                   score=round(float(r.score), 3), E=round(float(r.E), 1), N=round(float(r.N), 1),
                   other_year=(int(r.other_year) if r.source in OTHER_YEAR_SOURCES and not pd.isna(r.other_year) else None),
                   map=map_geo_admin_url(r.E, r.N, int(r.year)))
              for r in rows.itertuples()]
    (d / "candidates.json").write_text(json.dumps(items))
    page = (ROOT / "alpdet" / "label_page.html").read_text()
    (d / "index.html").write_text(page)
    return d / "index.html"


# ---------------------------------------------------------------- galerie
def write_gallery(det: pd.DataFrame, labels: pd.DataFrame | None, path: Path, max_per_source: int = 600) -> Path:
    lab = dict(zip(labels.id, labels.label)) if labels is not None and len(labels) else {}
    det = det.sort_values("score", ascending=False)
    shown = pd.concat([g.head(max_per_source) for _, g in det.groupby("source")])
    cards = []
    for r in shown.itertuples():
        rel = Path("..") / "work" / "chips" / f"{r.id}.jpg"
        l = lab.get(r.id, "")
        extra = f" · autre année {int(r.other_year)}" if r.source in OTHER_YEAR_SOURCES else ""
        if r.source == "couleur":
            extra = f" · {r.colour}, {r.status}" + extra
        cards.append(
            f'<figure class="card" data-source="{r.source}" data-year="{int(r.year)}" data-label="{html.escape(l)}">'
            f'<img loading="lazy" src="{rel.as_posix()}" alt="{r.id}">'
            f'<figcaption><b>{r.source}</b> · {int(r.year)} · carreau {r.tile} · score {r.score:.2f}{extra}'
            f'{" · <span class=lab>étiquette : " + html.escape(l) + "</span>" if l else ""}<br>'
            f'E {r.E:.1f} / N {r.N:.1f} · {r.lat:.6f}, {r.lon:.6f} · '
            f'<a target="_blank" href="{html.escape(map_geo_admin_url(r.E, r.N, int(r.year)))}">map.geo.admin.ch ({int(r.year)})</a> · '
            f'<a target="_blank" href="{html.escape(map_geo_admin_url(r.E, r.N))}">image actuelle</a> · <code>{r.id}</code>'
            f'</figcaption></figure>')
    counts = det.groupby(["source", "year"]).size().to_dict()
    summary = " · ".join(f"{s} {y} : {n}" for (s, y), n in sorted(counts.items()))
    tpl = (ROOT / "alpdet" / "gallery_page.html").read_text()
    out = tpl.replace("{{SUMMARY}}", html.escape(summary)).replace("{{N_SHOWN}}", str(len(shown))) \
             .replace("{{N_TOTAL}}", str(len(det))).replace("{{CARDS}}", "\n".join(cards))
    path.write_text(out)
    return path


def read_labels() -> pd.DataFrame:
    if not LABELS.exists():
        return pd.DataFrame(columns=["id", "label", "time"])
    lab = pd.read_csv(LABELS)
    return lab.drop_duplicates("id", keep="last")


def write_detections_csv(det: pd.DataFrame, path: Path) -> Path:
    cols = DET_COLS + [c for c in ("other_year", "absent_in", "single_year", "polarity", "length", "zpeak",
                                   "shadow_score", "ring_exg", "colour", "status", "chroma", "p_animal", "label",
                                   "label_source") if c in det.columns]
    det = det.copy()
    det["length_m"] = det.length * 0.25
    out = det[cols + ["length_m"]].sort_values(["source", "score"], ascending=[True, False]).copy()
    out["year"] = out.year.astype(int)
    for c, nd in (("E", 2), ("N", 2), ("lat", 7), ("lon", 7), ("x_px", 1), ("y_px", 1), ("score", 4),
                  ("length", 2), ("length_m", 2), ("zpeak", 2), ("shadow_score", 2), ("ring_exg", 3), ("chroma", 1),
                  ("p_animal", 4)):
        if c in out.columns:
            out[c] = out[c].astype(float).round(nd)
    if "other_year" in out.columns:
        out["other_year"] = out.other_year.astype("Int64")
    out.to_csv(path, index=False)
    return path
