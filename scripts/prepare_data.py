"""Ucitava obje baze, radi predobradu i podjelu te sprema rezultat u data/processed.

Pokretanje (iz korijena projekta):
    python scripts/prepare_data.py
"""
from __future__ import annotations

import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.data.loaders import load_mobisig, load_svc2004  # noqa: E402
from src.data.preprocess import FEATURES, duration_s, preprocess  # noqa: E402
from src.data.split import (build_protocol, check_no_leakage, forgeries_by_training_users,  # noqa: E402
                            key, make_folds)

SEED = 42
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "data", "raw")
OUT = os.path.join(ROOT, "data", "processed")


def describe(sigs: list[dict]) -> dict:
    n_pts = np.array([len(s["raw"]) for s in sigs])
    n_down = np.array([int((s["raw"][:, 4] > 0).sum()) for s in sigs])
    dur = np.array([duration_s(s) for s in sigs])
    dts = np.concatenate([np.diff(s["raw"][:, 2]) for s in sigs])
    dts = dts[dts > 0]
    press = np.concatenate([s["raw"][:, 3] for s in sigs])
    users = sorted({s["user"] for s in sigs})
    return dict(
        users=len(users),
        genuine=sum(s["kind"] == "genuine" for s in sigs),
        skilled=sum(s["kind"] == "skilled" for s in sigs),
        points_mean=float(n_pts.mean()), points_min=int(n_pts.min()), points_max=int(n_pts.max()),
        pen_down_mean=float(n_down.mean()),
        duration_mean_s=float(dur.mean()), duration_min_s=float(dur.min()), duration_max_s=float(dur.max()),
        sampling_step_median_ms=float(np.median(dts)),
        pressure_raw_min=float(press.min()), pressure_raw_max=float(press.max()),
    )


def main() -> None:
    os.makedirs(OUT, exist_ok=True)
    stats = {}
    for db, loader, path in [("svc2004", load_svc2004, os.path.join(RAW, "svc", "Task2")),
                             ("mobisig", load_mobisig, os.path.join(RAW, "mobisig"))]:
        sigs = loader(path)
        for s in sigs:
            s["key"] = key(s)
            s["feat"] = preprocess(s)
        stats[db] = describe(sigs)

        users = sorted({s["user"] for s in sigs})
        folds = make_folds(users, k=5, seed=SEED)
        for f in folds:
            check_no_leakage(f)
            f["test_protocol"] = build_protocol(sigs, f["test"], seed=SEED + f["fold"])
            f["val_protocol"] = build_protocol(sigs, f["val"], seed=SEED + 100 + f["fold"])
            f["test_forgeries_by_train_users"] = forgeries_by_training_users(sigs, f)
        stats[db]["folds"] = [dict(fold=f["fold"], train=len(f["train"]), val=len(f["val"]),
                                   test=len(f["test"]),
                                   test_forgeries_by_train_users=f["test_forgeries_by_train_users"])
                              for f in folds]

        with open(os.path.join(OUT, f"{db}.pkl"), "wb") as fh:
            pickle.dump(dict(signatures=sigs, features=FEATURES), fh)
        with open(os.path.join(OUT, f"{db}_folds.json"), "w") as fh:
            json.dump(folds, fh, indent=1)

    with open(os.path.join(OUT, "stats.json"), "w") as fh:
        json.dump(stats, fh, indent=1)
    print(json.dumps(stats, indent=1))


if __name__ == "__main__":
    main()
