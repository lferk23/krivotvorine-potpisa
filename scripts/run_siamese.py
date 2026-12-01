"""Pokus sa siamskom mrezom: 2 baze x 5 podjela x 2 varijante (bez/s krivotvorinama) x 3 seeda.

Za svaku podjelu i varijantu:
 1. z-normalizacija iz osoba za ucenje, preuzorkovanje na L tocaka
 2. ucenje enkodera na osobama za ucenje; najbolji model bira se po EER-u na validacijskim osobama
 3. prag = tocka jednake pogreske na validacijskim osobama
 4. ocjena testnih osoba

Pokretanje:
    python scripts/run_siamese.py                      (puni pokus: 1500 koraka, seedovi 0,1,2, obje baze)
    python scripts/run_siamese.py 1500 svc2004 0       (samo SVC2004 i samo seed 0)

Broj procesorskih niti zadaje se varijablom okoline TORCH_THREADS (zadano 1). S jednom niti
rezultati su isti pri svakom pokretanju; s vise niti mogu se malo razlikovati (vidi odjeljak 8.7).
"""
from __future__ import annotations

import csv
import json
import os
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import RESULTS, load_db, scaled_features, score_protocol, split_scores  # noqa: E402
from src.metrics import eer, summarize  # noqa: E402
from src.siamese import embed_all, enroll, resample, score, train_encoder  # noqa: E402

SEEDS = [0, 1, 2]
VARIANTS = {"bez_krivotvorina": False, "s_krivotvorinama": True}
torch.set_num_threads(int(os.environ.get("TORCH_THREADS", "1")))


def protocol_keys(protocol):
    return sorted({k for p in protocol for kind in ("refs", "genuine", "skilled", "random") for k in p[kind]})


def run(db: str, steps: int) -> dict:
    by_key, folds = load_db(db)
    rows_out, per_run = [], []
    for fold in folds:
        F = scaled_features(by_key, fold)
        data = {k: resample(v).astype(np.float32) for k, v in F.items()}
        val_keys = protocol_keys(fold["val_protocol"])
        test_keys = protocol_keys(fold["test_protocol"])

        def val_eer(model):
            E = embed_all(model, data, val_keys)
            s = split_scores(score_protocol(fold["val_protocol"], E, enroll, score))
            return eer(s["genuine"], s["skilled"])[0]

        for variant, use_f in VARIANTS.items():
            for seed in SEEDS:
                t0 = time.time()
                model = train_encoder({k: data[k] for k in data if by_key[k]["user"] in set(fold["train"])},
                                      fold["train"], use_f, seed=seed, steps=steps, val_fn=val_eer)
                Ev = embed_all(model, data, val_keys)
                vrows = score_protocol(fold["val_protocol"], Ev, enroll, score)
                vs = split_scores(vrows)
                thr = eer(vs["genuine"], vs["skilled"])[1]
                for r in vrows:
                    rows_out.append(dict(method=f"siamese_{variant}", db=db, fold=fold["fold"], seed=seed,
                                         split="val", **r))
                Et = embed_all(model, data, test_keys)
                rows = score_protocol(fold["test_protocol"], Et, enroll, score)
                res = summarize(split_scores(rows), thr)
                if db == "mobisig":
                    train = set(fold["train"])
                    g = np.array([r["score"] for r in rows if r["kind"] == "genuine"])
                    outside = np.array([r["score"] for r in rows if r["kind"] == "skilled"
                                        and by_key[r["key"]]["forger"] not in train])
                    res["EER_skilled_forgers_outside_train"] = eer(g, outside)[0]
                res.update(fold=fold["fold"], variant=variant, seed=seed)
                per_run.append(res)
                for r in rows:
                    rows_out.append(dict(method=f"siamese_{variant}", db=db, fold=fold["fold"], seed=seed,
                                         split="test", **r))
                print(f"{db} podjela {fold['fold']} {variant} seed {seed}: EER vjeste={res['EER_skilled']:.3f}, "
                      f"slucajne={res['EER_random']:.3f} ({time.time() - t0:.0f} s)", flush=True)

    summary = {}
    for variant in VARIANTS:
        runs = [r for r in per_run if r["variant"] == variant]
        keys = [k for k in runs[0] if isinstance(runs[0][k], float)]
        summary[variant] = {k: dict(mean=float(np.mean([r[k] for r in runs])),
                                    std=float(np.std([r[k] for r in runs]))) for k in keys}
    os.makedirs(os.path.join(RESULTS, "scores"), exist_ok=True)
    with open(os.path.join(RESULTS, "scores", f"siamese_{db}.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows_out[0].keys()))
        w.writeheader()
        w.writerows(rows_out)
    return dict(per_run=per_run, summary=summary, steps=steps, seeds=SEEDS)


def main() -> None:
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 1500
    dbs = sys.argv[2].split(",") if len(sys.argv) > 2 else ["svc2004", "mobisig"]
    if len(sys.argv) > 3:
        SEEDS[:] = [int(s) for s in sys.argv[3].split(",")]
    results = {db: run(db, steps) for db in dbs}
    path = os.path.join(RESULTS, "siamese_results.json")
    old = json.load(open(path)) if os.path.exists(path) else {}
    old.update(results)
    with open(path, "w") as fh:
        json.dump(old, fh, indent=1)
    for db, r in results.items():
        for v, s in r["summary"].items():
            print(db, v, json.dumps({k: f"{x['mean']:.3f} ± {x['std']:.3f}" for k, x in s.items()}))


if __name__ == "__main__":
    main()
