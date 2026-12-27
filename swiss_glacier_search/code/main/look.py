"""look.py OUT E N size_m years [res] : the same place on several flights side by side, with a cross-hair frame and a scale; north is up."""
import os, sys
S = "/data/glacier_work"; os.environ.setdefault("FINDER_SITES", S + "/search/sites_all.json"); os.environ.setdefault("FINDER_LIMIT_GB", "25"); sys.dont_write_bytecode = True; sys.path.insert(0, S + "/tools")
import cv2, numpy as np
from finder import photo, MissingPhoto
def panel(y, E, N, size, res, px=900, source="auto"):
    h = size / 2
    try: p = photo(int(y), E - h, N - h, E + h, N + h, res=res, on_missing="mark", source=source); a = p.img
    except MissingPhoto: a = np.full((50, 50, 3), 200, np.uint8)
    a = cv2.resize(a, (px, px), interpolation=cv2.INTER_NEAREST if a.shape[0] * 3 < px else cv2.INTER_AREA if a.shape[0] > px else cv2.INTER_CUBIC).copy()
    bar = max(v for v in (1, 2, 5, 10, 20, 50, 100, 200, 500) if v <= size / 3); L = int(bar * px / size); cv2.rectangle(a, (15, px - 40), (15 + L + 10, px - 8), (255, 255, 255), -1); cv2.line(a, (20, px - 15), (20 + L, px - 15), (0, 0, 0), 3); cv2.putText(a, f"{bar} m", (20, px - 22), cv2.FONT_HERSHEY_SIMPLEX, .55, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.rectangle(a, (10, 8), (330, 38), (255, 255, 255), -1); cv2.putText(a, f"{y}  E{E:.0f} N{N:.0f}", (16, 30), cv2.FONT_HERSHEY_SIMPLEX, .65, (0, 0, 0), 1, cv2.LINE_AA); return a
def strip(out, E, N, size, years, res=None, marks=(), px=900):
    res = res or (0.1 if size <= 100 else 0.25 if size <= 260 else 0.5 if size <= 600 else 1); P = []
    for y in years:
        a = panel(y, E, N, size, res, px)
        for m in marks: x, yy = (m[0] - E + size / 2) * px / size, (N + size / 2 - m[1]) * px / size; cv2.circle(a, (int(x), int(yy)), 16, (255, 0, 255), 2, cv2.LINE_AA); cv2.putText(a, str(m[2]) if len(m) > 2 else "", (int(x) + 18, int(yy) - 10), cv2.FONT_HERSHEY_SIMPLEX, .7, (255, 0, 255), 2, cv2.LINE_AA)
        P.append(a); P.append(np.full((px, 8, 3), 255, np.uint8))
    cv2.imwrite(out, np.hstack(P[:-1])[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 92]); return out
if __name__ == "__main__":
    out, E, N, size, years = sys.argv[1], float(sys.argv[2]), float(sys.argv[3]), float(sys.argv[4]), sys.argv[5].split(","); print(strip(out, E, N, size, years, float(sys.argv[6]) if len(sys.argv) > 6 else None))
