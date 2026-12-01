"""Mjere evaluacije. Konvencija: MANJI rezultat = vjerojatnije stvarni potpis (udaljenost).

FAR(t) = udio krivotvorina s rezultatom <= t (prihvacene)
FRR(t) = udio stvarnih potpisa s rezultatom > t (odbijene)
"""
from __future__ import annotations

import numpy as np
from sklearn.metrics import roc_auc_score


def far_frr(genuine: np.ndarray, impostor: np.ndarray, t: float) -> tuple[float, float]:
    return float(np.mean(impostor <= t)), float(np.mean(genuine > t))


def eer(genuine: np.ndarray, impostor: np.ndarray) -> tuple[float, float]:
    """Vraca (EER, prag). Pragovi su sve opazene vrijednosti; uzima se tocka gdje je |FAR-FRR| najmanji."""
    thr = np.unique(np.concatenate([genuine, impostor]))
    g = np.sort(genuine)
    im = np.sort(impostor)
    far = np.searchsorted(im, thr, side="right") / len(im)
    frr = 1.0 - np.searchsorted(g, thr, side="right") / len(g)
    i = int(np.argmin(np.abs(far - frr)))
    return float((far[i] + frr[i]) / 2.0), float(thr[i])


def auc(genuine: np.ndarray, impostor: np.ndarray) -> float:
    """Povrsina ispod ROC krivulje; stvarni potpisi su pozitivna klasa, pa se rezultat negira."""
    y = np.concatenate([np.ones(len(genuine)), np.zeros(len(impostor))])
    s = -np.concatenate([genuine, impostor])
    return float(roc_auc_score(y, s))


def summarize(scores: dict, threshold: float) -> dict:
    """scores = dict(genuine=..., skilled=..., random=...) za testne osobe; prag s validacije."""
    g, sk, rd = (np.asarray(scores[k]) for k in ("genuine", "skilled", "random"))
    far_sk, frr = far_frr(g, sk, threshold)
    far_rd, _ = far_frr(g, rd, threshold)
    return dict(
        threshold=threshold,
        FRR=frr, FAR_skilled=far_sk, FAR_random=far_rd,
        EER_skilled=eer(g, sk)[0], EER_random=eer(g, rd)[0],
        AUC_skilled=auc(g, sk), AUC_random=auc(g, rd),
    )
