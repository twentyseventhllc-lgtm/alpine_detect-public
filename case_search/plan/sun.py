"""Was the zone in the sun when the aircraft passed?  Shadow of the mountains on the height model (50 m).  python -m case_search.plan.sun"""
import json, math
import numpy as np
from ..flow import model, track
from ..flow.grids import DX, ROOT


def sun(lat, lon, doy, utc):
    """Height and direction of the sun in degrees (good to about half a degree)."""
    g = 2 * math.pi / 365 * (doy - 1 + (utc - 12) / 24); dec = .006918 - .399912 * math.cos(g) + .070257 * math.sin(g) - .006758 * math.cos(2 * g) + .000907 * math.sin(2 * g); eq = 229.18 * (.000075 + .001868 * math.cos(g) - .032077 * math.sin(g) - .014615 * math.cos(2 * g) - .040849 * math.sin(2 * g))
    h = math.radians((utc * 60 + eq + 4 * lon) / 4 - 180); a = math.radians(lat); el = math.asin(math.sin(a) * math.sin(dec) + math.cos(a) * math.cos(dec) * math.cos(h)); az = math.atan2(math.sin(h), math.cos(h) * math.sin(a) - math.tan(dec) * math.cos(a)) + math.pi; return math.degrees(el), math.degrees(az) % 360


def lit(ice, el, az):
    z = ice.z24; dx, dy = math.sin(math.radians(az)), math.cos(math.radians(az)); X, Y = np.meshgrid(ice.x, ice.y); L = np.ones(z.shape, bool)
    for r in np.arange(DX, 6000, DX):
        i = np.round((ice.y[0] - (Y + dy * r)) / DX).astype(int); j = np.round((X + dx * r - ice.x[0]) / DX).astype(int); ok = (i >= 0) & (j >= 0) & (i < z.shape[0]) & (j < z.shape[1]); L &= ~(ok & (z[i.clip(0, z.shape[0] - 1), j.clip(0, z.shape[1] - 1)] > z + r * math.tan(math.radians(el)) + 10))
    return L


if __name__ == "__main__":
    ice = model.Ice("ALE"); C = [json.load(open(ROOT / f"case_search/maps/out/T_ROT{k}.json")) for k in ("2013", "2006a", "2006b")]; d = sum(np.load(ROOT / "work/case_search" / f"map_{c['case']}.npz")["d2027"] * c["chance_lying_open_2027"] for c in C); z5, z8 = track.zone(d, .5), track.zone(d, .8); O = {}
    for name, doy, utc in (("2026-07-24 11:05 UTC", 205, 11.08), ("2026-09-03 10:28 UTC", 246, 10.47)):
        el, az = sun(46.53, 7.95, doy, utc); q = lit(ice, el, az); i, j = int(round((ice.y[0] - 1152875) / DX)), int(round((2639675 - ice.x[0]) / DX)); O[name] = dict(sun_height=round(el, 1), sun_direction=round(az, 1), share_of_chance_in_the_sun_50=round(float((d * z5 * q).sum() / (d * z5).sum()), 2), share_of_chance_in_the_sun_80=round(float((d * z8 * q).sum() / (d * z8).sum()), 2), best_point_in_the_sun=bool(q[i, j]), height_of_best_point=round(float(ice.z24[i, j])))
        if name[:10] != "2026-09-03": continue      # flight height read for this day only
        h = 6769.; O[name]["pixel_cm_at_best_point"] = round((h - ice.z24[i, j]) / .107 * .00000376 * 100, 1); O[name]["pixel_cm_middle_of_zone"] = round(float((h - np.median(ice.z24[z5])) / .107 * .00000376 * 100), 1)
    print(json.dumps(O, indent=1)); json.dump(O, open(ROOT / "case_search/plan/sun_rottal.json", "w"), indent=1)
