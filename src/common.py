"""Zajednicke pomocne funkcije: ucitavanje pripremljenih podataka, z-normalizacija, ocjena protokola."""
from __future__ import annotations

import json
import os
import pickle

import numpy as np

from src.data.split import fit_feature_scaler

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PROCESSED = os.path.join(ROOT, "data", "processed")
RESULTS = os.path.join(ROOT, "results")

# podskupovi znacajki (indeksi u FEATURES = x, y, vx, vy, ax, ay, pressure)
FEATURE_SETS = {
    "xy": [0, 1],
    "xy+v": [0, 1, 2, 3],
    "xy+v+p": [0, 1, 2, 3, 6],
    "sve": [0, 1, 2, 3, 4, 5, 6],
}


def load_db(db: str):
    with open(os.path.join(PROCESSED, f"{db}.pkl"), "rb") as fh:
        sigs = pickle.load(fh)["signatures"]
    with open(os.path.join(PROCESSED, f"{db}_folds.json")) as fh:
        folds = json.load(fh)
    return {s["key"]: s for s in sigs}, folds


def scaled_features(by_key: dict, fold: dict) -> dict:
    """z-normalizacija s parametrima izracunatim SAMO na stvarnim potpisima osoba za ucenje."""
    train = set(fold["train"])
    sc = fit_feature_scaler([s["feat"] for s in by_key.values()
                             if s["user"] in train and s["kind"] == "genuine"])
    return {k: (s["feat"] - sc["mean"]) / sc["std"] for k, s in by_key.items()}


def score_protocol(protocol: list[dict], feats: dict, enroll, score) -> dict:
    """Za svaku osobu: upis s referentnim potpisima, zatim ocjena svih testnih potpisa.

    Vraca popis redaka (osoba, kljuc, vrsta, rezultat)."""
    rows = []
    for p in protocol:
        model = enroll([feats[k] for k in p["refs"]])
        for kind in ("genuine", "skilled", "random"):
            for k in p[kind]:
                rows.append(dict(user=p["user"], key=k, kind=kind, score=score(model, feats[k])))
    return rows


def split_scores(rows: list[dict]) -> dict:
    return {kind: np.array([r["score"] for r in rows if r["kind"] == kind])
            for kind in ("genuine", "skilled", "random")}
