"""Étiquetage par agents IA (lecture visuelle des vignettes), en double aveugle, puis consensus.

Ce ne sont PAS des étiquettes humaines : chaque étiquette garde sa provenance (« ia_consensus »,
« ia_arbitrage »...), et le rapport les présente comme telles.

    python -m alpdet.ai_label sheets            # planches numérotées pour les deux passes A et B
    python -m alpdet.ai_label merge             # accord A/B, désaccords à arbitrer, consensus
    python -m alpdet.ai_label final             # écrit labels/labels.csv (consensus + arbitrage)

Planches : work/ai_label/<passe>/sheet_NNN.jpg (8 vignettes numérotées), manifeste work/ai_label/<passe>/manifest.json.
Réponses des agents : work/ai_label/results/<passe>_<nom>.json, liste de
    {"sheet": "sheet_012", "k": 3, "label": "...", "years_visible": [2017, 2023], "confidence": "haute|moyenne|basse", "note": "..."}
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from .export import CHIPS, LABELS, WORK

AI = WORK / "ai_label"
LABEL_SET = ("animal", "pas_animal", "personne", "objet", "incertain")
PER_SHEET = 8


def _header(k: int, width: int) -> np.ndarray:
    bar = np.full((34, width, 3), 255, np.uint8)
    cv2.putText(bar, f"#{k}", (8, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.95, (0, 0, 0), 2, cv2.LINE_AA)
    return bar


def sheets(ids: list[str], name: str, seed: int, per_sheet: int = PER_SHEET) -> dict:
    """Planches numérotées, ordre mélangé (graine différente par passe : voisinages différents)."""
    out = AI / name
    out.mkdir(parents=True, exist_ok=True)
    order = list(np.random.default_rng(seed).permutation(ids))
    manifest = {}
    for i in range(0, len(order), per_sheet):
        chunk = order[i:i + per_sheet]
        rows = []
        for k, cid in enumerate(chunk, 1):
            im = cv2.imread(str(CHIPS / f"{cid}.jpg"))
            rows += [_header(k, im.shape[1]), im]
        w = max(r.shape[1] for r in rows)
        rows = [np.pad(r, ((0, 0), (0, w - r.shape[1]), (0, 0)), constant_values=255) for r in rows]
        sname = f"sheet_{i // per_sheet:03d}"
        cv2.imwrite(str(out / f"{sname}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 90])
        manifest[sname] = chunk
    (out / "manifest.json").write_text(json.dumps(manifest, indent=0))
    return manifest


def read_pass(name: str) -> pd.DataFrame:
    man = json.loads((AI / name / "manifest.json").read_text())
    rows = []
    for f in sorted((AI / "results").glob(f"{name}_*.json")):
        for r in json.loads(f.read_text()):
            ids = man.get(r.get("sheet"), [])
            k = int(r.get("k", 0))
            if 1 <= k <= len(ids):
                rows.append(dict(id=ids[k - 1], label=str(r.get("label", "")).strip(), agent=f.stem,
                                 confidence=r.get("confidence"), years_visible=r.get("years_visible"),
                                 note=r.get("note", "")))
    df = pd.DataFrame(rows)
    if len(df):
        df = df[df.label.isin(LABEL_SET)].drop_duplicates("id", keep="last")
    return df


def cohen_kappa(a: pd.Series, b: pd.Series) -> float:
    cats = sorted(set(a) | set(b))
    po = float((a.values == b.values).mean())
    pe = sum(float((a == c).mean()) * float((b == c).mean()) for c in cats)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def merge() -> dict:
    A, B = read_pass("A"), read_pass("B")
    m = A.merge(B, on="id", suffixes=("_a", "_b"))
    agree = m.label_a == m.label_b
    res = dict(n_A=len(A), n_B=len(B), n_both=len(m), agreement=round(float(agree.mean()), 3) if len(m) else None,
               kappa=round(cohen_kappa(m.label_a, m.label_b), 3) if len(m) else None,
               confusion=pd.crosstab(m.label_a, m.label_b).to_dict() if len(m) else {})
    m[~agree].to_csv(AI / "disagreements.csv", index=False)
    m.to_csv(AI / "passes_AB.csv", index=False)
    (AI / "agreement.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def final() -> pd.DataFrame:
    """Consensus A = B, sinon arbitrage (passe C sur les désaccords, vote à la majorité, sinon « incertain »)."""
    m = pd.read_csv(AI / "passes_AB.csv")
    C = read_pass("C") if (AI / "C" / "manifest.json").exists() else pd.DataFrame(columns=["id", "label"])
    m = m.merge(C[["id", "label"]].rename(columns={"label": "label_c"}), on="id", how="left")

    def vote(r):
        if r.label_a == r.label_b:
            return r.label_a, "ia_consensus"
        if isinstance(r.label_c, str) and r.label_c in (r.label_a, r.label_b):
            return r.label_c, "ia_arbitrage"
        return "incertain", "ia_desaccord"
    v = m.apply(vote, axis=1, result_type="expand")
    m["label"], m["label_source"] = v[0], v[1]
    m.to_csv(AI / "final_detail.csv", index=False)
    LABELS.parent.mkdir(parents=True, exist_ok=True)
    keep_human = pd.DataFrame()
    if LABELS.exists():  # les éventuelles étiquettes humaines restent prioritaires
        old = pd.read_csv(LABELS)
        keep_human = old[~old.time.astype(str).str.startswith("ia_")]
    out = m[["id", "label"]].assign(time=m.label_source)
    out = out[~out.id.isin(keep_human.id)] if len(keep_human) else out
    pd.concat([out, keep_human], ignore_index=True).to_csv(LABELS, index=False)
    return m


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sheets", "merge", "final", "sheets_c"])
    a = ap.parse_args()
    if a.cmd == "sheets":
        q = json.loads((WORK / "label" / "candidates.json").read_text())
        ids = [d["id"] for d in q]
        for name, seed in (("A", 11), ("B", 22)):
            man = sheets(ids, name, seed)
            print(name, len(ids), "vignettes,", len(man), "planches")
    elif a.cmd == "sheets_c":
        d = pd.read_csv(AI / "disagreements.csv")
        man = sheets(list(d.id), "C", 33)
        print("C", len(d), "vignettes,", len(man), "planches")
    elif a.cmd == "merge":
        print(json.dumps(merge(), indent=1, ensure_ascii=False))
    else:
        m = final()
        print(m.label_source.value_counts().to_dict(), m.label.value_counts().to_dict())
