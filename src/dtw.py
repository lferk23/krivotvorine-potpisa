"""Dinamicko vremensko poravnanje (DTW) i verifikator koji se na njemu temelji.

Kumulativna udaljenost (Sakoe i Chiba, 1978):
    D(i, j) = d(a_i, b_j) + min(D(i-1, j), D(i, j-1), D(i-1, j-1))
uz Sakoe-Chiba ogranicenje: |i - j * n/m| <= w, gdje je w dio duljine duljeg niza.

Verifikacija (po uzoru na Kholmatov i Yanikoglu, 2005): testni potpis usporeduje se sa
svih 5 referentnih; udaljenosti do najblizeg, najdaljeg i do predloska dijele se
odgovarajucim prosjekom unutar referentnog skupa. Rezultat je prosjek tih triju omjera:
manji rezultat = slicniji potpis.
"""
from __future__ import annotations

import numpy as np
from numba import njit


@njit(cache=True)
def _dtw_matrix(a: np.ndarray, b: np.ndarray, band: float) -> np.ndarray:
    n, m = a.shape[0], b.shape[0]
    w = max(int(band * max(n, m)), abs(n - m) + 1) if band > 0 else max(n, m)
    D = np.full((n + 1, m + 1), np.inf)
    D[0, 0] = 0.0
    for i in range(1, n + 1):
        centre = int(i * m / n)
        lo, hi = max(1, centre - w), min(m, centre + w)
        for j in range(lo, hi + 1):
            cost = 0.0
            for k in range(a.shape[1]):
                diff = a[i - 1, k] - b[j - 1, k]
                cost += diff * diff
            cost = np.sqrt(cost)
            best = D[i - 1, j]
            if D[i, j - 1] < best:
                best = D[i, j - 1]
            if D[i - 1, j - 1] < best:
                best = D[i - 1, j - 1]
            D[i, j] = cost + best
    return D


def dtw_distance(a: np.ndarray, b: np.ndarray, band: float = 0.1) -> float:
    """DTW udaljenost podijeljena zbrojem duljina nizova (da duzi potpisi ne budu kaznjeni)."""
    D = _dtw_matrix(np.ascontiguousarray(a, dtype=np.float64),
                    np.ascontiguousarray(b, dtype=np.float64), band)
    return float(D[-1, -1] / (len(a) + len(b)))


def dtw_path(a: np.ndarray, b: np.ndarray, band: float = 0.1):
    """Putanja poravnanja (popis parova indeksa) i lokalna udaljenost za svaki par."""
    a = np.ascontiguousarray(a, dtype=np.float64)
    b = np.ascontiguousarray(b, dtype=np.float64)
    D = _dtw_matrix(a, b, band)
    i, j = len(a), len(b)
    path = [(i - 1, j - 1)]
    while i > 1 or j > 1:
        options = [(D[i - 1, j - 1], i - 1, j - 1), (D[i - 1, j], i - 1, j), (D[i, j - 1], i, j - 1)]
        _, i, j = min(options, key=lambda o: o[0])
        path.append((i - 1, j - 1))
    path = path[::-1]
    local = np.array([np.linalg.norm(a[p] - b[q]) for p, q in path])
    return path, local


class DTWVerifier:
    """Upis korisnika s referentnim potpisima i ocjena testnog potpisa."""

    def __init__(self, band: float = 0.1):
        self.band = band

    def enroll(self, refs: list[np.ndarray]) -> dict:
        k = len(refs)
        d = np.zeros((k, k))
        for i in range(k):
            for j in range(i + 1, k):
                d[i, j] = d[j, i] = dtw_distance(refs[i], refs[j], self.band)
        off = d + np.diag(np.full(k, np.inf))
        template = int(np.argmin(d.sum(axis=1)))          # potpis najblizi svim ostalima
        nearest = off.min(axis=1)                          # svaki referentni do najblizeg drugog
        farthest = d.max(axis=1)
        to_template = np.delete(d[template], template)
        eps = 1e-9
        return dict(refs=refs, template=template,
                    avg_min=nearest.mean() + eps, avg_max=farthest.mean() + eps,
                    avg_template=to_template.mean() + eps)

    def score(self, model: dict, sig: np.ndarray) -> float:
        dists = np.array([dtw_distance(sig, r, self.band) for r in model["refs"]])
        r_min = dists.min() / model["avg_min"]
        r_max = dists.max() / model["avg_max"]
        r_tpl = dists[model["template"]] / model["avg_template"]
        return float((r_min + r_max + r_tpl) / 3.0)
