"""Classifieur animal / pas animal sur vignettes 64x64, entraîné sur labels/labels.csv.

    .venv/bin/python -m alpdet.classify train     # entraîne, évalue sur le jeu de test mis de côté
    .venv/bin/python -m alpdet.classify predict   # note tous les candidats (p_animal)

Jeu de test : 25 % des étiquettes, choisi par hachage de l'identifiant (stable quand on ajoute des étiquettes).
Positif = « animal ». Négatif = « pas_animal », « personne » et « objet ». « incertain » est ignoré.
Seuls les candidats des sources « blob » et « changement » servent (le détecteur couleur vise le matériel).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

from .export import LABELS, OUT, cls_chips, load_candidates, read_labels
from .tiles import ROOT

MODELS = ROOT / "models"
MIN_POS, MIN_NEG = 15, 15
ANIMAL_SOURCES = ("blob", "changement")
FEATURES = ["polarity", "length", "width", "elong", "area", "zpeak", "log_resp", "shadow_score", "z_sun_side",
            "z_shadow_side", "ring_exg", "ring_sd", "blob_exg", "saturation", "n_within_10m", "r", "g", "b"]
DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"


def is_test(i: str) -> bool:
    return int(hashlib.sha1(i.encode()).hexdigest(), 16) % 4 == 0


# ---------------------------------------------------------------- modèles
class SmallCNN(nn.Module):
    def __init__(self):
        super().__init__()
        def blk(i, o):
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU(),
                                 nn.Conv2d(o, o, 3, padding=1), nn.BatchNorm2d(o), nn.ReLU())
        self.f = nn.Sequential(blk(3, 24), nn.MaxPool2d(2), blk(24, 48), nn.MaxPool2d(2), blk(48, 96),
                               nn.AdaptiveAvgPool2d(1))
        self.head = nn.Sequential(nn.Dropout(0.3), nn.Linear(96, 1))

    def forward(self, x):
        return self.head(self.f(x).flatten(1)).squeeze(1)


def resnet18():
    from torchvision.models import ResNet18_Weights, resnet18 as rn
    m = rn(weights=ResNet18_Weights.IMAGENET1K_V1)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(512, 1))
    return m


MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def to_tensor(chips: np.ndarray, kind: str) -> torch.Tensor:
    x = torch.from_numpy(chips).permute(0, 3, 1, 2).float() / 255
    x = (x - MEAN) / STD
    if kind == "resnet18":
        x = F.interpolate(x, size=128, mode="bilinear", align_corners=False)
    return x


def augment(x: torch.Tensor) -> torch.Tensor:
    if torch.rand(1) < 0.5:
        x = x.flip(3)
    if torch.rand(1) < 0.5:
        x = x.flip(2)
    k = int(torch.randint(0, 4, (1,)))
    x = torch.rot90(x, k, (2, 3))
    return x * (1 + 0.1 * (torch.rand(x.shape[0], 1, 1, 1) - 0.5)) + 0.1 * (torch.rand(x.shape[0], 3, 1, 1) - 0.5)


def train_net(kind: str, X: torch.Tensor, y: np.ndarray, epochs=60, seed=0) -> nn.Module:
    torch.manual_seed(seed)
    net = (SmallCNN() if kind == "small_cnn" else resnet18()).to(DEVICE)
    lr = 2e-3 if kind == "small_cnn" else 3e-4
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    yt = torch.tensor(y, dtype=torch.float32)
    pos_w = torch.tensor([float((len(y) - y.sum()) / max(y.sum(), 1))], dtype=torch.float32, device=DEVICE)
    bs = 32
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(y))
        for i in range(0, len(y), bs):
            idx = perm[i:i + bs]
            xb, yb = augment(X[idx]).to(DEVICE), yt[idx].to(DEVICE)
            loss = F.binary_cross_entropy_with_logits(net(xb).view(-1), yb, pos_weight=pos_w)
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
    return net


@torch.no_grad()
def predict_net(net: nn.Module, X: torch.Tensor, tta=True, bs=512) -> np.ndarray:
    net.eval()
    out = []
    for i in range(0, len(X), bs):
        xb = X[i:i + bs].to(DEVICE)
        if tta:
            p = torch.stack([torch.sigmoid(net(torch.rot90(xb, k, (2, 3))).view(-1)) for k in range(4)]).mean(0)
        else:
            p = torch.sigmoid(net(xb).view(-1))
        out.append(p.cpu().numpy())
    return np.concatenate(out) if out else np.zeros(0)


def logreg(Xf: np.ndarray, y: np.ndarray, l2=1.0, iters=2000):
    mu, sd = Xf.mean(0), Xf.std(0) + 1e-6
    Z = torch.tensor((Xf - mu) / sd, dtype=torch.float32)
    w = torch.zeros(Z.shape[1], requires_grad=True); b = torch.zeros(1, requires_grad=True)
    yt = torch.tensor(y, dtype=torch.float32)
    pw = torch.tensor([(len(y) - y.sum()) / max(y.sum(), 1)])
    opt = torch.optim.LBFGS([w, b], max_iter=iters)
    def closure():
        opt.zero_grad()
        loss = F.binary_cross_entropy_with_logits(Z @ w + b, yt, pos_weight=pw) + l2 * (w ** 2).sum() / len(y)
        loss.backward(); return loss
    opt.step(closure)
    return lambda Xn: torch.sigmoid(torch.tensor((Xn - mu) / sd, dtype=torch.float32) @ w + b).detach().numpy()


# ---------------------------------------------------------------- métriques
def wilson(k: int, n: int, z=1.96):
    if n == 0:
        return (math.nan, math.nan)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(c - h, 3), round(c + h, 3))


def metrics(y: np.ndarray, p: np.ndarray, thr=0.5) -> dict:
    pred = p >= thr
    tp, fp, fn = int((pred & (y == 1)).sum()), int((pred & (y == 0)).sum()), int((~pred & (y == 1)).sum())
    prec = tp / (tp + fp) if tp + fp else math.nan
    rec = tp / (tp + fn) if tp + fn else math.nan
    order = np.argsort(-p)
    ys = y[order]
    ap = float(np.sum(np.cumsum(ys) / np.arange(1, len(ys) + 1) * ys) / max(ys.sum(), 1))
    return dict(n=int(len(y)), n_pos=int(y.sum()), tp=tp, fp=fp, fn=fn,
                precision=round(prec, 3) if prec == prec else None, precision_ic95=wilson(tp, tp + fp),
                recall=round(rec, 3) if rec == rec else None, recall_ic95=wilson(tp, tp + fn),
                average_precision=round(ap, 3))


# ---------------------------------------------------------------- données étiquetées
TARGETS = {"animal": ("animal",), "vivant": ("animal", "personne")}   # vivant = animal ou personne


def _suffix(target: str) -> str:
    return "" if target == "animal" else f"_{target}"


def labeled_set(target: str = "animal"):
    lab = read_labels()
    lab = lab[lab.label.isin(["animal", "pas_animal", "personne", "objet"])]
    cand = load_candidates()
    cand = cand[cand.source.isin(ANIMAL_SOURCES)]
    df = cand.merge(lab[["id", "label"]], on="id", how="inner")
    df["y"] = df.label.isin(TARGETS[target]).astype(int)
    df["test"] = df.id.map(is_test).astype(bool)
    return df.reset_index(drop=True)


def train(target: str = "animal"):
    df = labeled_set(target)
    mfile = OUT / f"classifier_metrics{_suffix(target)}.json"
    OUT.mkdir(exist_ok=True)
    if not len(df):
        msg = "Aucune étiquette animal / pas_animal / personne dans labels/labels.csv : classifieur non entraîné."
        print(msg)
        mfile.write_text(json.dumps(dict(status="non mesuré", reason=msg, n_labels=0),
                                                                indent=1, ensure_ascii=False))
        return None
    tr, te = df[~df.test], df[df.test]
    info = dict(target=target, positifs=list(TARGETS[target]), n_labels=len(df), n_pos=int(df.y.sum()), n_train=len(tr), n_test=len(te),
                n_pos_train=int(tr.y.sum()), n_pos_test=int(te.y.sum()))
    print(info)
    if tr.y.sum() < MIN_POS or (len(tr) - tr.y.sum()) < MIN_NEG or te.y.sum() < 3:
        msg = (f"Pas assez d'étiquettes pour entraîner et évaluer honnêtement : il faut au moins {MIN_POS} positifs "
               f"et {MIN_NEG} négatifs dans l'entraînement et 3 positifs dans le test. Actuel : {info}.")
        print(msg)
        mfile.write_text(json.dumps(dict(status="non mesuré", reason=msg, **info), indent=1,
                                                                ensure_ascii=False))
        return None
    t0 = time.time()
    chips = cls_chips(df)
    res = dict(status="mesuré", **info, models={})
    MODELS.mkdir(exist_ok=True)
    Xf = df[FEATURES].fillna(0).values.astype(np.float64)
    f = logreg(Xf[~df.test.values], tr.y.values)
    res["models"]["regression_logistique_caracteristiques"] = metrics(te.y.values, f(Xf[df.test.values]))
    for kind in ("small_cnn", "resnet18"):
        X = to_tensor(chips, kind)
        net = train_net(kind, X[~torch.tensor(df.test.values)], tr.y.values)
        p = predict_net(net, X[torch.tensor(df.test.values)])
        res["models"][kind] = metrics(te.y.values, p)
        torch.save(net.state_dict(), MODELS / f"{kind}{_suffix(target)}.pt")
        print(kind, res["models"][kind], flush=True)
    best = max(("small_cnn", "resnet18"), key=lambda k: res["models"][k]["average_precision"])
    res["best"] = best
    res["train_seconds"] = round(time.time() - t0)
    mfile.write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))
    return res


def predict(min_heuristic: float = 0.0, target: str = "animal"):
    """Applique le meilleur modèle à tous les candidats ; écrit outputs/classifier_scores[_cible].csv.gz."""
    mfile = OUT / f"classifier_metrics{_suffix(target)}.json"
    if not mfile.exists() or json.loads(mfile.read_text()).get("status") != "mesuré":
        print("Aucun modèle évalué : lancer d'abord `train` avec assez d'étiquettes.")
        return None
    best = json.loads(mfile.read_text())["best"]
    net = SmallCNN() if best == "small_cnn" else resnet18()
    net.load_state_dict(torch.load(MODELS / f"{best}{_suffix(target)}.pt", map_location="cpu"))
    net = net.to(DEVICE)
    cand = load_candidates()
    cand = cand[cand.source.isin(ANIMAL_SOURCES) & (cand.score >= min_heuristic)]
    outs = []
    for (tile, year), g in cand.groupby(["tile", "year"]):
        chips = cls_chips(g)
        p = predict_net(net, to_tensor(chips, best), tta=False)
        outs.append(g[["id"]].assign(**{f"p_{target}": p}))
        print(tile, year, len(g), "candidats, p>=0.5 :", int((p >= 0.5).sum()), flush=True)
    sc = pd.concat(outs)
    sc.to_csv(OUT / f"classifier_scores{_suffix(target)}.csv.gz", index=False)
    return sc


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "predict"])
    ap.add_argument("--target", choices=sorted(TARGETS), default="animal",
                    help="animal (défaut) ou vivant = animal ou personne")
    a = ap.parse_args()
    train(a.target) if a.cmd == "train" else predict(target=a.target)
