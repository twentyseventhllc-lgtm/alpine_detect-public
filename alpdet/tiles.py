"""Carreaux SWISSIMAGE 10 cm : nommage, URLs, téléchargement, géoréférencement."""
from __future__ import annotations

import os
import time
from dataclasses import dataclass
from pathlib import Path

import requests
from pyproj import Transformer

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
# Carreaux 2023 déjà téléchargés dans une session précédente (on ne les recopie pas, on les lie).
LEGACY_DIR = Path(os.environ.get("ALPDET_2023_DIR", ROOT / "data" / "raw_2023_local"))
URL_TMPL = (
    "https://data.geo.admin.ch/ch.swisstopo.swissimage-dop10/"
    "swissimage-dop10_{year}_{e}-{n}/swissimage-dop10_{year}_{e}-{n}_0.1_2056.tif"
)
DOWNLOAD_BUDGET_BYTES = 5 * 1000**3  # « 5 Go » compté au plus strict (octets décimaux)
LEDGER = ROOT / "data" / "download_ledger.csv"

_to_wgs84 = Transformer.from_crs(2056, 4326, always_xy=True)


@dataclass(frozen=True)
class Tile:
    year: int
    e: int  # km, coin sud-ouest
    n: int  # km, coin sud-ouest

    @property
    def name(self) -> str:
        return f"{self.e}-{self.n}"

    @property
    def url(self) -> str:
        return URL_TMPL.format(year=self.year, e=self.e, n=self.n)

    @property
    def path(self) -> Path:
        return RAW / str(self.year) / f"swissimage_{self.year}_{self.e}-{self.n}.tif"


def parse_tiles(spec: str, years: list[int]) -> list[Tile]:
    """'2623-2627x1091-1094' ou '2625-1093,2626-1092' -> liste de Tile pour chaque année."""
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "x" in part:
            er, nr = part.split("x")
            e0, e1 = (int(v) for v in er.split("-"))
            n0, n1 = (int(v) for v in nr.split("-"))
            pairs = [(e, n) for e in range(e0, e1 + 1) for n in range(n0, n1 + 1)]
        else:
            e, n = (int(v) for v in part.split("-"))
            pairs = [(e, n)]
        for y in years:
            out += [Tile(y, e, n) for e, n in pairs]
    return out


def lv95_to_wgs84(e: float, n: float) -> tuple[float, float]:
    lon, lat = _to_wgs84.transform(e, n)
    return lat, lon


def map_geo_admin_url(e: float, n: float, year: int | None = None) -> str:
    url = f"https://map.geo.admin.ch/#/map?lang=fr&center={e:.1f},{n:.1f}&z=13&crosshair=marker,{e:.1f},{n:.1f}"
    if year:
        url += f"&bgLayer=void&layers=ch.swisstopo.swissimage-product@year={year}"
    else:
        url += "&bgLayer=ch.swisstopo.swissimage"
    return url


def _ledger_total() -> int:
    if not LEDGER.exists():
        return 0
    return sum(int(l.split(",")[1]) for l in LEDGER.read_text().splitlines()[1:] if l.strip())


def _ledger_add(what: str, nbytes: int) -> None:
    LEDGER.parent.mkdir(parents=True, exist_ok=True)
    new = not LEDGER.exists()
    with LEDGER.open("a") as f:
        if new:
            f.write("item,bytes,time\n")
        f.write(f"{what},{nbytes},{time.strftime('%Y-%m-%dT%H:%M:%S')}\n")


def ensure_tile(t: Tile, retries: int = 3) -> Path:
    """Télécharge le carreau s'il manque (ou lie un fichier déjà présent). Ne supprime jamais rien."""
    t.path.parent.mkdir(parents=True, exist_ok=True)
    if t.path.exists() and t.path.stat().st_size > 1_000_000:
        return t.path
    legacy = LEGACY_DIR / f"swissimage_{t.year}_{t.e}-{t.n}.tif"
    if legacy.exists():
        if t.path.is_symlink() or t.path.exists():
            t.path.unlink()  # seulement un lien cassé ou un fichier partiel de notre propre dossier
        os.symlink(legacy, t.path)
        return t.path
    head = requests.head(t.url, timeout=60)
    head.raise_for_status()
    size = int(head.headers.get("content-length", 0))
    if _ledger_total() + size > DOWNLOAD_BUDGET_BYTES:
        raise RuntimeError(f"Budget de téléchargement de 5 Go dépassé, {t} non téléchargé")
    tmp = t.path.with_suffix(".part")
    for attempt in range(retries):
        try:
            with requests.get(t.url, stream=True, timeout=120) as r:
                r.raise_for_status()
                with tmp.open("wb") as f:
                    for chunk in r.iter_content(1 << 20):
                        f.write(chunk)
            if size and tmp.stat().st_size != size:
                raise IOError(f"taille {tmp.stat().st_size} != {size}")
            tmp.rename(t.path)
            _ledger_add(f"tile_{t.year}_{t.name}", size)
            return t.path
        except Exception as exc:  # réseau instable : on réessaie
            print(f"  échec {t} ({exc}), essai {attempt + 1}/{retries}")
            time.sleep(5)
    raise RuntimeError(f"Téléchargement impossible : {t}")


if __name__ == "__main__":
    import argparse
    from concurrent.futures import ThreadPoolExecutor

    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", default="2623-2627x1091-1094")
    ap.add_argument("--years", default="2020,2023")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    tiles = parse_tiles(a.tiles, [int(y) for y in a.years.split(",")])
    with ThreadPoolExecutor(a.workers) as ex:
        for t, p in zip(tiles, ex.map(ensure_tile, tiles)):
            print(t.year, t.name, p.stat().st_size // 1_000_000, "Mo")
    print("Total téléchargé (registre) :", round(_ledger_total() / 1e9, 2), "Go")
