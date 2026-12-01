"""Pokus s DTW verifikatorom na obje baze i svih 5 podjela.

Za svaku podjelu posebno:
 1. odabir postavki na VALIDACIJSKIM osobama te podjele (najmanji EER za vjeste krivotvorine):
    - normalizacija znacajki: z-normalizacija iz osoba za ucenje ili z-normalizacija svakog potpisa
    - podskup znacajki
    - sirina Sakoe-Chiba pojasa
 2. prag = tocka jednake pogreske na validacijskim osobama
 3. ocjena testnih osoba s odabranim postavkama i pragom
Testne osobe ne sudjeluju ni u jednom odabiru.

Pokretanje: python scripts/run_dtw.py
"""
from __future__ import annotations

import csv
import itertools
import json
import os
import sys
import time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import FEATURE_SETS, RESULTS, load_db, scaled_features, score_protocol, split_scores  # noqa: E402
from src.dtw import DTWVerifier  # noqa: E402
from src.metrics import eer, summarize  # noqa: E402

NORMS = ["skup_za_ucenje", "po_potpisu"]
BANDS = [0.1, 0.2]
FEATS = ["xy+v", "xy+v+p", "sve"]


def per_signature_z(f: np.ndarray) -> np.ndarray:
    s = f.std(axis=0)
    s[s == 0] = 1
    return (f - f.mean(axis=0)) / s


def features_for(by_key, fold, norm, feat):
    F = scaled_features(by_key, fold) if norm == "skup_za_ucenje" else \
        {k: per_signature_z(s["feat"]) for k, s in by_key.items()}
    return {k: v[:, FEATURE_SETS[feat]] for k, v in F.items()}


def run(db: str) -> dict:
    by_key, folds = load_db(db)
    out_rows, per_fold = [], []
    for fold in folds:
        t0 = time.time()
        val = {}
        for norm, band, feat in itertools.product(NORMS, BANDS, FEATS):
            ver = DTWVerifier(band=band)
            s = split_scores(score_protocol(fold["val_protocol"], features_for(by_key, fold, norm, feat),
                                            ver.enroll, ver.score))
            val[(norm, band, feat)] = eer(s["genuine"], s["skilled"])[0]
        norm, band, feat = min(val, key=val.get)
        F = features_for(by_key, fold, norm, feat)
        ver = DTWVerifier(band=band)
        vrows = score_protocol(fold["val_protocol"], F, ver.enroll, ver.score)
        vs = split_scores(vrows)
        thr = eer(vs["genuine"], vs["skilled"])[1]
        rows = score_protocol(fold["test_protocol"], F, ver.enroll, ver.score)
        res = summarize(split_scores(rows), thr)
        if db == "mobisig":
            train = set(fold["train"])
            g = np.array([r["score"] for r in rows if r["kind"] == "genuine"])
            outside = np.array([r["score"] for r in rows if r["kind"] == "skilled"
                                and by_key[r["key"]]["forger"] not in train])
            res["EER_skilled_forgers_outside_train"] = eer(g, outside)[0]
        res.update(fold=fold["fold"], normalization=norm, band=band, features=feat,
                   val_EER_skilled_best=val[(norm, band, feat)])
        per_fold.append(res)
        for split, rr in (("val", vrows), ("test", rows)):
            for r in rr:
                out_rows.append(dict(method="dtw", db=db, fold=fold["fold"], seed=0, split=split, **r))
        print(f"{db} podjela {fold['fold']}: {norm}, pojas={band}, {feat} | EER vjeste={res['EER_skilled']:.3f}, "
              f"slucajne={res['EER_random']:.3f} ({time.time() - t0:.0f} s)", flush=True)

    keys = [k for k in per_fold[0] if isinstance(per_fold[0][k], float) and k not in ("band",)]
    summary = {k: dict(mean=float(np.mean([f[k] for f in per_fold])),
                       std=float(np.std([f[k] for f in per_fold]))) for k in keys}
    os.makedirs(os.path.join(RESULTS, "scores"), exist_ok=True)
    with open(os.path.join(RESULTS, "scores", f"dtw_{db}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    return dict(per_fold=per_fold, summary=summary)


def main() -> None:
    results = {db: run(db) for db in ("svc2004", "mobisig")}
    with open(os.path.join(RESULTS, "dtw_results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    for db, r in results.items():
        print(db, json.dumps({k: f"{v['mean']:.3f} ± {v['std']:.3f}" for k, v in r["summary"].items()}))


if __name__ == "__main__":
    main()
