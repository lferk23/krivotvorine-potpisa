"""Predobrada potpisa: od sirovih tocaka do vremenskog niza znacajki.

Koraci za svaki potpis zasebno (zato ovdje nema curenja podataka):
 1. vrijeme u sekundama od pocetka potpisa, uz popravak vremenskih oznaka koje se ponavljaju
 2. brzina i akceleracija iz polozaja i vremena (racunaju se na cijeloj putanji)
 3. uklanjanje tocaka u kojima olovka ne dodiruje podlogu (samo SVC2004)
 4. pomak potpisa u ishodiste (teziste) i skaliranje na jedinicnu velicinu
 5. tlak u SVC2004 podijeljen s 1023 (najveca vrijednost u bazi; dokumentacija raspon ne navodi);
    MOBISIG ga vec biljezi kao decimalni broj (0,1 do 1,74), pa se ne mijenja

z-normalizacija znacajki NIJE ovdje: ona se racuna na osobama iz skupa za ucenje
(src/data/split.py -> fit_feature_scaler), da testni podaci ne bi utjecali na nju.
"""
from __future__ import annotations

import numpy as np

FEATURES = ["x", "y", "vx", "vy", "ax", "ay", "pressure"]

# najveca vrijednost tlaka koju uredaj biljezi
PRESSURE_MAX = {"svc2004": 1023.0, "mobisig": 1.0}


def _fix_time(t_ms: np.ndarray) -> np.ndarray:
    """Vrijeme u sekundama; ponovljene ili padajuce oznake zamijeni medijanskim korakom."""
    t = (t_ms - t_ms[0]) / 1000.0
    dt = np.diff(t)
    good = dt[dt > 0]
    step = np.median(good) if len(good) else 0.01
    dt = np.where(dt > 0, dt, step)
    return np.concatenate([[0.0], np.cumsum(dt)])


def preprocess(sig: dict) -> np.ndarray:
    """Vraca polje (broj tocaka x 7) sa znacajkama iz FEATURES."""
    raw = sig["raw"]
    x, y, t_ms, p, pen = raw[:, 0], raw[:, 1], raw[:, 2], raw[:, 3], raw[:, 4]
    t = _fix_time(t_ms)

    vx, vy = np.gradient(x, t), np.gradient(y, t)
    ax, ay = np.gradient(vx, t), np.gradient(vy, t)

    keep = pen > 0
    if keep.sum() < 5:  # gotovo nikad, ali da ne ostanemo bez tocaka
        keep = np.ones_like(pen, dtype=bool)
    x, y, vx, vy, ax, ay, p = (a[keep] for a in (x, y, vx, vy, ax, ay, p))

    # polozaj: teziste u ishodistu, velicina = korijen srednje kvadratne udaljenosti od tezista
    cx, cy = x.mean(), y.mean()
    scale = np.sqrt(((x - cx) ** 2 + (y - cy) ** 2).mean()) or 1.0
    x, y = (x - cx) / scale, (y - cy) / scale
    vx, vy, ax, ay = vx / scale, vy / scale, ax / scale, ay / scale

    p = p / PRESSURE_MAX[sig["db"]]
    return np.column_stack([x, y, vx, vy, ax, ay, p]).astype(np.float32)


def duration_s(sig: dict) -> float:
    return float((sig["raw"][-1, 2] - sig["raw"][0, 2]) / 1000.0)
