"""Images SWISSIMAGE à 50 cm par le service de cartes de swisstopo : ~1,4 Mo par km2 au lieu de ~47.

    python -m alpdet.wms 2017,2020,2023 2624-1090 2625-1090 ...

Chaque fichier est ajouté au registre data/download_ledger.csv. Arrêt si la limite de 5 Go est atteinte.
"""
from __future__ import annotations

import datetime
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from .tiles import ROOT

LEDGER = ROOT / "data" / "download_ledger.csv"
LIMIT = 5_112_500_000          # 5,0 Go au départ ; relevé de 0,1 Go puis de 12,5 Mo le 2026-12-20, chaque fois avec accord (Aletsch, puis 40 blocs du haut du Gorner)
URL = ("https://wms.geo.admin.ch/?SERVICE=WMS&REQUEST=GetMap&VERSION=1.3.0&LAYERS=ch.swisstopo.swissimage-product"
       "&STYLES=&CRS=EPSG:2056&BBOX={e}000,{n}000,{e1}000,{n1}000&WIDTH=2000&HEIGHT=2000&FORMAT=image/jpeg&TIME={y}")


def total() -> int:
    return sum(int(l.split(",")[1]) for l in LEDGER.read_text().splitlines()[1:] if l.strip())


def get(job):
    y, t = job
    e, n = (int(v) for v in t.split("-"))
    f = ROOT / "data" / "wms" / str(y) / f"swissimage_{y}_{t}_50cm.jpg"
    if f.exists() or (ROOT / "data" / "raw" / str(y) / f"swissimage_{y}_{t}.tif").exists():
        return None
    for k in range(4):
        try:
            b = urllib.request.urlopen(URL.format(e=e, n=n, e1=e + 1, n1=n + 1, y=y), timeout=60).read()
            break
        except OSError as err:
            if k == 3:
                return f"{y} {t} : {err}"
            time.sleep(3 * (k + 1))
    if b[:2] != b"\xff\xd8":
        return f"{y} {t} : pas une image"
    f.parent.mkdir(parents=True, exist_ok=True); f.write_bytes(b)
    return f"wms_{y}_{t}", len(b)


def main(years, tiles):
    jobs = [(y, t) for y in years for t in tiles]
    if total() + 2.5e6 * len(jobs) > LIMIT:
        raise SystemExit("limite de 5 Go : téléchargement refusé")
    with ThreadPoolExecutor(4) as ex:
        res = [r for r in ex.map(get, jobs) if r]
    now = datetime.datetime.now().isoformat(timespec="seconds")
    ok = [r for r in res if isinstance(r, tuple)]
    known = {l.split(",")[0] for l in LEDGER.read_text().splitlines()}
    with LEDGER.open("a") as fh:   # tout fichier présent et pas encore compté, y compris d'un essai interrompu
        for f in sorted((ROOT / "data" / "wms").glob("*/*.jpg")):
            k = f"wms_{f.parent.name}_{f.stem.split('_')[2]}"
            if k not in known:
                fh.write(f"{k},{f.stat().st_size},{now}\n")
    print(len(ok), "images,", round(sum(b for _, b in ok) / 1e6, 1), "Mo | total", round(total() / 1e9, 3), "Go |",
          [r for r in res if isinstance(r, str)])


if __name__ == "__main__":
    main([int(y) for y in sys.argv[1].split(",")], sys.argv[2:])
