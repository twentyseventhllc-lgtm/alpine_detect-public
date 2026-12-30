"""Splits the usable cases into tuning and held out (rule in RULES.md) and writes the check sums. Run once, before the first score."""
import hashlib, json
from pathlib import Path
V = Path(__file__).parent; ROOT = V.parents[1]
FIND = dict(P01="MH1970", P02="MH1979", P03="TSF1942", P04="LAG1987", P05="STO1990", P06="CHE1971", P07="COR1974", P08="THE1986", P09="OGH1994b", P10="TRI1992", P11="KMH2019")
if __name__ == "__main__":
    F = json.load(open(ROOT / "case_search/private/find_points.json")); ok, no = [], {}
    for f in sorted((V / "loss").glob("*.json")):
        L = json.load(open(f)); i = L["id"]; p = F[FIND.get(i, i)]
        if i == "HUF1929": no[i] = "the dead person is not identified; the link is a press theory"
        elif L["grade"] == "D": no[i] = "loss grade D: only a region known"
        elif not p.get("usable") or p.get("sigma") is None: no[i] = "find place not known well enough"
        else: ok.append(i)
    rest = sorted((i for i in ok if i != "ALE1926"), key=lambda i: hashlib.sha256(i.encode()).hexdigest()); k = round(len(rest) / 4); json.dump(dict(tuning=["ALE1926"] + sorted(rest[:k]), heldout=sorted(rest[k:]), not_used=no, aircraft=["GAU1946", "JFF1968", "CLA1963"], weak_find_place=["P02", "P09"], find_id=FIND), open(V / "split.json", "w"), indent=1)
    H = [ROOT / "case_search/private/find_points.json", V / "score.py"] + sorted((V / "loss").glob("*.json")) + sorted((ROOT / "case_search/flow").glob("*.py")); open(V / "hashes.txt", "w").write("".join(f"{hashlib.sha256(f.read_bytes()).hexdigest()}  {f.relative_to(ROOT)}\n" for f in H)); print(open(V / "split.json").read())
