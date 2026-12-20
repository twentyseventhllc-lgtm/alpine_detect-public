"""Traite une liste de carreaux (candidats blob + changements). Deux passes : soleil médian par année en secours."""
from __future__ import annotations

import argparse
import json
import time

import numpy as np

from .process import WORK, process_tile
from .tiles import parse_tiles


def main(tiles_spec: str, years: list[int], workers: int = 3) -> list[dict]:
    pairs = sorted({(t.e, t.n) for t in parse_tiles(tiles_spec, years[:1])})
    fallback_file = WORK / "sun_fallback.json"
    fallback = {int(k): v for k, v in json.loads(fallback_file.read_text()).items()} if fallback_file.exists() else None
    from concurrent.futures import ProcessPoolExecutor
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        futs = {ex.submit(process_tile, e, n, years, fallback): (e, n) for e, n in pairs}
        res = []
        for f in futs:
            s = f.result()
            res.append(s)
            print(f"{s['tile']}  blobs={s['n_blob']}  changements={s['n_change']}  "
                  f"soleil={ {y: v.get('sun_azimuth_deg') for y, v in s['sun'].items()} }  ({time.time()-t0:.0f}s)", flush=True)
    # médiane par année des estimations fiables -> secours pour les carreaux où l'image ne suffit pas
    fb = {}
    for y in years:
        good = [r["sun"][y] for r in res if r["sun"][y].get("source") == "image" and r["sun"][y].get("ok")
                and r["sun"][y]["n_pairs"] >= 60 and r["sun"][y]["frac_within_30deg"] >= 0.35]
        if good:
            az0 = np.array([g["shadow_azimuth_deg"] for g in good])
            ref = float(np.degrees(np.angle(np.mean(np.exp(1j * np.radians(az0))))))
            dev = (az0 - ref + 180) % 360 - 180
            good = [g for g, d in zip(good, dev) if abs(d - np.median(dev)) <= 25] or good
            a = float(np.angle(np.mean([np.exp(1j * np.arctan2(g["dy"], g["dx"])) for g in good])))
            az = float((ref + np.median([(g["shadow_azimuth_deg"] - ref + 180) % 360 - 180 for g in good])) % 360)
            fb[y] = dict(ok=True, dx=float(np.cos(a)), dy=float(np.sin(a)), shadow_azimuth_deg=round(az, 1),
                         sun_azimuth_deg=round((az + 180) % 360, 1), n_tiles=len(good), n_pairs=0, frac_within_30deg=1)
    if fallback:  # on garde les directions déjà établies, on ajoute seulement les années nouvelles
        fb = {**fb, **fallback}
    if len(pairs) >= 5 or not fallback_file.exists():
        fallback_file.write_text(json.dumps(fb, indent=1))
    def outlier(sun, y):
        """Estimation absente, peu concentrée, ou à plus de 25° de la médiane de l'année."""
        if sun.get("source") != "image" or not sun.get("ok") or sun["n_pairs"] < 60 or sun["frac_within_30deg"] < 0.35:
            return True
        if y in fb:
            d = abs((sun["shadow_azimuth_deg"] - fb[y]["shadow_azimuth_deg"] + 180) % 360 - 180)
            return d > 25
        return False
    # à refaire : carreaux dont le soleil est douteux pour une année qui n'avait pas encore de direction de secours
    redo = [r["tile"] for r in res for y in years if outlier(r["sun"][y], y) and (fallback is None or y not in fallback)]
    if redo:
        print("Carreaux à refaire avec la direction médiane du soleil :", sorted(set(redo)), flush=True)
        redo = sorted(set(redo))
        with ProcessPoolExecutor(workers) as ex:   # en parallèle, comme le premier passage
            again = list(ex.map(process_tile, *zip(*[(int(t.split("-")[0]), int(t.split("-")[1]), years, fb) for t in redo])))
        res = [r for r in res if r["tile"] not in redo] + again
    # on met à jour le résumé global sans effacer les carreaux traités lors d'autres exécutions
    sfile = WORK / "tiles_summary.json"
    prev = {r["tile"]: r for r in json.loads(sfile.read_text())} if sfile.exists() else {}
    prev.update({r["tile"]: json.loads(json.dumps(r, default=float)) for r in res})
    sfile.write_text(json.dumps(sorted(prev.values(), key=lambda r: r["tile"]), indent=1, default=float))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tiles", default="2623-2627x1091-1094")
    ap.add_argument("--years", default="2020,2023")
    ap.add_argument("--workers", type=int, default=3)
    a = ap.parse_args()
    main(a.tiles, [int(y) for y in a.years.split(",")], a.workers)
