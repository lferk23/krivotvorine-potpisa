"""Ablacija DTW postavki: EER na TESTNIM osobama za svaku od 12 kombinacija postavki.

Sluzi SAMO za prikaz koliko pojedina postavka utjece na rezultat (poglavlje 8).
Ne koristi se za odabir postavki: odabir u run_dtw.py radi se iskljucivo na validacijskim osobama.

Pokretanje: python scripts/ablation_dtw.py
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import RESULTS, load_db, score_protocol, split_scores  # noqa: E402
from src.dtw import DTWVerifier  # noqa: E402
from src.metrics import eer  # noqa: E402
from scripts.run_dtw import BANDS, FEATS, NORMS, features_for  # noqa: E402


def run(db: str) -> list[dict]:
    by_key, folds = load_db(db)
    out = []
    for norm, feat in itertools.product(NORMS, FEATS):
        cache = {f["fold"]: features_for(by_key, f, norm, feat) for f in folds}
        for band in BANDS:
            ver = DTWVerifier(band=band)
            ev = []
            for fold in folds:
                s = split_scores(score_protocol(fold["test_protocol"], cache[fold["fold"]], ver.enroll, ver.score))
                ev.append((eer(s["genuine"], s["skilled"])[0], eer(s["genuine"], s["random"])[0]))
            ev = np.array(ev)
            row = dict(db=db, normalization=norm, features=feat, band=band,
                       EER_skilled=float(ev[:, 0].mean()), EER_skilled_std=float(ev[:, 0].std()),
                       EER_random=float(ev[:, 1].mean()))
            out.append(row)
            print(row, flush=True)
    return out


def main():
    res = [r for db in ("svc2004", "mobisig") for r in run(db)]
    with open(os.path.join(RESULTS, "ablation_dtw.json"), "w") as fh:
        json.dump(res, fh, indent=1)


if __name__ == "__main__":
    main()
