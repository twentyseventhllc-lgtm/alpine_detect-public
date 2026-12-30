"""Completes trift_test.py: that one measured only the 3,290 most crowded groups (found by the independent reviewer).  Here every other group of the infrared lists that fits the rules in the raw list is loaded from the original photo and measured with the same rules.

    python -m case_search.rescore.trift_test_all SEARCH_FOLDER GROUPS.csv OUT.csv       GROUPS.csv: k_, E, N, flight, lrmax, lrmin, lbmax, lbmin, sig (748 groups, reviewer's list)
"""
import io, json, sqlite3, sys, tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd


def main(search, groups, out):
    sys.path[:0] = [str(search), str(search / "clust")]
    import fastread, feat
    K = {k["id"]: k for k in json.load(open(search / "kry_all.json"))}; L = pd.read_csv(groups); db = Path(tempfile.mkdtemp()) / "w.db"; c = sqlite3.connect(db); c.execute("create table w(k integer primary key,z blob)")

    def load(r):
        d = fastread.read(K[r.flight]["nrgb"], r.E - 8, r.N - 8, r.E + 8, r.N + 8, conns=2); b = io.BytesIO(); a = np.asarray(d["img"]); a = a.astype(np.uint16) * (257 if a.dtype == np.uint8 else 1); np.savez_compressed(b, img=a, E0=d["E0"], N1=d["N1"], res=d["res"]); return r.k_, b.getvalue()
    with ThreadPoolExecutor(12) as ex:
        for k, z in ex.map(load, L.itertuples()): c.execute("insert into w values(?,?)", (k, z))
    c.commit(); feat.D = f"file:{db}?mode=ro"; F = pd.DataFrame([x for x in (feat.one((int(r.k_), r.E, r.N, r.flight)) for r in L.itertuples()) if x]).merge(L, on="k_"); col = np.maximum(F.lrmax_y - F.lrmin_y, F.lbmax_y - F.lbmin_y)
    ok = (F.n_in >= 3) & F.a_in.between(.2, 3) & (col >= .2) & (F.qmax >= 1.5) & (F.n_out == 0) & (F.green <= .02) & (F.snow <= .05); print(len(L), "groups,", len(F), "measured,", int(ok.sum()), "pass"); F[ok].to_csv(out, index=False)


if __name__ == "__main__": main(Path(sys.argv[1]), *sys.argv[2:4])
