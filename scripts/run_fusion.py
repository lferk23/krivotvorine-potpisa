"""Fuzija rezultata DTW-a i siamske mreze.

Za svaku podjelu (i svaki seed mreze):
 1. rezultati obiju metoda normaliziraju se z-normalizacijom s parametrima s VALIDACIJSKIH osoba
 2. fuzija = w * DTW + (1 - w) * mreza; tezina w bira se na validacijskim osobama (korak 0,1)
 3. prag = tocka jednake pogreske fuzije na validacijskim osobama
 4. ocjena testnih osoba

Koristi se varijanta mreze s boljim prosjecnim EER-om na validaciji (odluka po podjeli).
Pokretanje: python scripts/run_fusion.py   (nakon run_dtw.py i run_siamese.py)
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import RESULTS, load_db  # noqa: E402
from src.metrics import eer, summarize  # noqa: E402

WEIGHTS = np.round(np.arange(0, 1.01, 0.1), 1)


def zparams(x):
    return x.mean(), x.std() or 1.0


def run(db: str) -> dict:
    by_key, folds = load_db(db)
    dtw = pd.read_csv(os.path.join(RESULTS, "scores", f"dtw_{db}.csv"))
    sia = pd.read_csv(os.path.join(RESULTS, "scores", f"siamese_{db}.csv"))
    per_run, rows_out = [], []
    for fold in folds:
        f = fold["fold"]
        d = dtw[dtw.fold == f]
        s_f = sia[sia.fold == f]
        # izbor varijante mreze po validaciji
        val_by_variant = {}
        for m, grp in s_f[s_f.split == "val"].groupby("method"):
            vals = []
            for _, g in grp.groupby("seed"):
                vals.append(eer(g[g.kind == "genuine"].score.values, g[g.kind == "skilled"].score.values)[0])
            val_by_variant[m] = np.mean(vals)
        method = min(val_by_variant, key=val_by_variant.get)
        for seed, s in s_f[s_f.method == method].groupby("seed"):
            res = {}
            merged = {}
            for split in ("val", "test"):
                a = d[d.split == split].set_index(["user", "key"])["score"]
                b = s[s.split == split].set_index(["user", "key"])
                m = b.join(a.rename("dtw"))
                merged[split] = m.rename(columns={"score": "net"})
            v = merged["val"]
            mu_d, sd_d = zparams(v.dtw.values)
            mu_n, sd_n = zparams(v.net.values)

            def fuse(df, w):
                return w * (df.dtw.values - mu_d) / sd_d + (1 - w) * (df.net.values - mu_n) / sd_n

            best_w, best_e = None, np.inf
            for w in WEIGHTS:
                fv = fuse(v, w)
                e = eer(fv[v.kind == "genuine"], fv[v.kind == "skilled"])[0]
                if e < best_e - 1e-12:
                    best_w, best_e = w, e
            fv = fuse(v, best_w)
            thr = eer(fv[v.kind == "genuine"], fv[v.kind == "skilled"])[1]
            t = merged["test"]
            ft = fuse(t, best_w)
            for (u, k), kind, sc in zip(t.index, t.kind.values, ft):
                rows_out.append(dict(method="fuzija", db=db, fold=f, seed=int(seed), split="test",
                                     user=u, key=k, kind=kind, score=float(sc)))
            scores = {k: ft[t.kind.values == k] for k in ("genuine", "skilled", "random")}
            res = summarize(scores, thr)
            if db == "mobisig":
                train = set(fold["train"])
                mask = (t.kind.values == "skilled") & np.array(
                    [by_key[k]["forger"] not in train for k in t.index.get_level_values("key")])
                res["EER_skilled_forgers_outside_train"] = eer(scores["genuine"], ft[mask])[0]
            res.update(fold=f, seed=int(seed), network=method, weight_dtw=float(best_w))
            per_run.append(res)
            print(f"{db} podjela {f} seed {seed}: {method}, w_DTW={best_w}, EER vjeste={res['EER_skilled']:.3f}",
                  flush=True)
    pd.DataFrame(rows_out).to_csv(os.path.join(RESULTS, "scores", f"fuzija_{db}.csv"), index=False)
    keys = [k for k in per_run[0] if isinstance(per_run[0][k], float)]
    summary = {k: dict(mean=float(np.mean([r[k] for r in per_run])),
                       std=float(np.std([r[k] for r in per_run]))) for k in keys}
    return dict(per_run=per_run, summary=summary)


def main():
    results = {db: run(db) for db in ("svc2004", "mobisig")}
    with open(os.path.join(RESULTS, "fusion_results.json"), "w") as fh:
        json.dump(results, fh, indent=1)
    for db, r in results.items():
        print(db, json.dumps({k: f"{v['mean']:.3f} ± {v['std']:.3f}" for k, v in r["summary"].items()}))


if __name__ == "__main__":
    main()
