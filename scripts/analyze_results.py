"""Analiza rezultata za poglavlje 8.

 1. zbirna tablica svih metoda (prosjek i std kroz podjele, za mrezu i fuziju i kroz seedove)
 2. usporedba po podjelama (u koliko podjela je koja metoda bolja)
 3. DET krivulje (spojeni testni rezultati svih podjela)
 4. analiza pogresaka po osobama za DTW (koliko su pogreske koncentrirane)
 5. povezanost rezultata DTW-a i mreze (objasnjava koliko fuzija moze dodati)
 6. odabir primjera za vizualizaciju pogresaka

Pokretanje: python scripts/analyze_results.py   (nakon run_dtw, run_siamese, run_fusion)
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import norm, spearmanr  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import RESULTS, load_db  # noqa: E402
from src.metrics import eer  # noqa: E402

DBS = {"svc2004": "SVC2004 (olovka)", "mobisig": "MOBISIG (prst)"}
METHODS = {"dtw": "DTW", "siamese_bez_krivotvorina": "Mreža bez krivotvorina",
           "siamese_s_krivotvorinama": "Mreža s krivotvorinama", "fuzija": "Fuzija"}
COLORS = {"dtw": "#1f5f99", "siamese_bez_krivotvorina": "#d9822b",
          "siamese_s_krivotvorinama": "#b8a24a", "fuzija": "#3a8a4f"}
STYLES = {"dtw": "-", "siamese_bez_krivotvorina": "--", "siamese_s_krivotvorinama": ":", "fuzija": "-."}


def load_scores(db):
    d = pd.read_csv(os.path.join(RESULTS, "scores", f"dtw_{db}.csv"))
    s = pd.read_csv(os.path.join(RESULTS, "scores", f"siamese_{db}.csv"))
    f = pd.read_csv(os.path.join(RESULTS, "scores", f"fuzija_{db}.csv"))
    return pd.concat([d, s, f], ignore_index=True)


def summary_table():
    dtw = json.load(open(os.path.join(RESULTS, "dtw_results.json")))
    sia = json.load(open(os.path.join(RESULTS, "siamese_results.json")))
    fus = json.load(open(os.path.join(RESULTS, "fusion_results.json")))
    out = {}
    for db in DBS:
        out[db] = {"dtw": dtw[db]["summary"], "fuzija": fus[db]["summary"]}
        for v, s in sia[db]["summary"].items():
            out[db][f"siamese_{v}"] = s
    return out


def per_fold(db):
    """EER za vjeste po podjeli; za mrezu i fuziju prosjek kroz seedove."""
    dtw = {r["fold"]: r["EER_skilled"] for r in json.load(open(os.path.join(RESULTS, "dtw_results.json")))[db]["per_fold"]}
    sia = json.load(open(os.path.join(RESULTS, "siamese_results.json")))[db]["per_run"]
    fus = json.load(open(os.path.join(RESULTS, "fusion_results.json")))[db]["per_run"]
    rows = []
    for f in sorted(dtw):
        row = dict(fold=f, dtw=dtw[f],
                   fuzija=float(np.mean([r["EER_skilled"] for r in fus if r["fold"] == f])),
                   w_dtw=[r["weight_dtw"] for r in fus if r["fold"] == f])
        for v in ("bez_krivotvorina", "s_krivotvorinama"):
            row[f"siamese_{v}"] = float(np.mean([r["EER_skilled"] for r in sia if r["fold"] == f and r["variant"] == v]))
        rows.append(row)
    return rows


def det_points(g, im):
    thr = np.unique(np.concatenate([g, im]))
    gs, ims = np.sort(g), np.sort(im)
    far = np.searchsorted(ims, thr, side="right") / len(ims)
    frr = 1 - np.searchsorted(gs, thr, side="right") / len(gs)
    return far, frr


def plot_det(all_scores):
    lim = (0.002, 0.6)
    ticks = [0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4]
    fig, axes = plt.subplots(2, 2, figsize=(10, 9.4))
    for i, db in enumerate(DBS):
        t = all_scores[db][all_scores[db].split == "test"]
        for j, kind in enumerate(("skilled", "random")):
            ax = axes[i, j]
            for m in METHODS:
                x = t[t.method == m]
                far, frr = det_points(x[x.kind == "genuine"].score.values, x[x.kind == kind].score.values)
                ok = (far > 0) & (frr > 0)
                ax.plot(norm.ppf(np.clip(far[ok], *lim)), norm.ppf(np.clip(frr[ok], *lim)),
                        STYLES[m], color=COLORS[m], lw=1.8, label=METHODS[m])
            tt = norm.ppf(ticks)
            ax.set_xticks(tt); ax.set_yticks(tt)
            lab = [f"{100 * v:g}" for v in ticks]
            ax.set_xticklabels(lab); ax.set_yticklabels(lab)
            ax.set_xlim(norm.ppf(lim)); ax.set_ylim(norm.ppf(lim))
            ax.plot(norm.ppf(lim), norm.ppf(lim), color="0.75", lw=0.8)
            ax.grid(True, color="0.9")
            ax.set_xlabel("FAR (%)"); ax.set_ylabel("FRR (%)")
            vrsta = "vješte krivotvorine" if kind == "skilled" else "slučajne krivotvorine"
            ax.set_title(f"{DBS[db]}: {vrsta}", fontsize=11)
            if i == 0 and j == 0:
                ax.legend(fontsize=9, loc="upper right")
    fig.tight_layout()
    out = os.path.join(RESULTS, "figures", "det_krivulje.png")
    fig.savefig(out, dpi=200)
    return out


def per_user_dtw(db, scores):
    """Pri pragu s validacije: koliko pogresaka otpada na najgore osobe."""
    cfg = {r["fold"]: r["threshold"] for r in json.load(open(os.path.join(RESULTS, "dtw_results.json")))[db]["per_fold"]}
    t = scores[(scores.method == "dtw") & (scores.split == "test")].copy()
    t["thr"] = t.fold.map(cfg)
    t["err"] = np.where(t.kind == "genuine", t.score > t.thr, t.score <= t.thr)
    u = t.groupby(["user", "kind"]).err.sum().unstack(fill_value=0)
    n = t.groupby(["user", "kind"]).size().unstack(fill_value=0)
    res = {}
    for kind in ("genuine", "skilled"):
        e = u[kind].sort_values(ascending=False)
        k = max(1, int(round(0.2 * len(e))))
        res[kind] = dict(
            users=len(e), total_errors=int(e.sum()), per_signature_n=int(n[kind].iloc[0]),
            share_top20pct=float(e.iloc[:k].sum() / max(e.sum(), 1)), top20pct_users=k,
            users_without_errors=int((e == 0).sum()),
            worst=[(usr, int(v)) for usr, v in e.iloc[:5].items()])
    return res


def correlation(db, scores):
    """Spearmanova korelacija rezultata DTW-a i mreze na istim testnim potpisima (seed 0)."""
    t = scores[scores.split == "test"]
    d = t[t.method == "dtw"].set_index(["fold", "key"]).score
    out = {}
    for v in ("siamese_bez_krivotvorina", "siamese_s_krivotvorinama"):
        s = t[(t.method == v) & (t.seed == 0)].set_index(["fold", "key"]).score
        j = pd.concat([d.rename("d"), s.rename("s")], axis=1).dropna()
        kinds = t[t.method == "dtw"].set_index(["fold", "key"]).kind.reindex(j.index)
        out[v] = {k: float(spearmanr(j.d[kinds == k], j.s[kinds == k])[0]) for k in ("genuine", "skilled")}
    return out


def failure_examples(db, scores):
    """Najlakse prihvacena krivotvorina i najteze prihvacen stvarni potpis kod DTW-a."""
    cfg = {r["fold"]: r["threshold"] for r in json.load(open(os.path.join(RESULTS, "dtw_results.json")))[db]["per_fold"]}
    t = scores[(scores.method == "dtw") & (scores.split == "test")].copy()
    t["margin"] = t.score - t.fold.map(cfg)
    sk = t[t.kind == "skilled"].sort_values("margin")
    best_forg = sk.iloc[0]
    gen_same = t[(t.kind == "genuine") & (t.user == best_forg.user)].sort_values("margin", ascending=False).iloc[0]
    return dict(user=best_forg.user, forgery=best_forg.key, forgery_score=float(best_forg.score),
                genuine=gen_same.key, genuine_score=float(gen_same.score),
                threshold=float(cfg[best_forg.fold]),
                user_accepted_forgeries=int((sk[sk.user == best_forg.user].margin <= 0).sum()))


def main():
    os.makedirs(os.path.join(RESULTS, "figures"), exist_ok=True)
    scores = {db: load_scores(db) for db in DBS}
    by_key = {db: load_db(db)[0] for db in DBS}
    rep = dict(summary=summary_table(), det_figure=plot_det(scores))
    for db in DBS:
        rep[db] = dict(per_fold=per_fold(db), per_user_dtw=per_user_dtw(db, scores[db]),
                       correlation=correlation(db, scores[db]), failure=failure_examples(db, scores[db]))
        # tko je krivotvoritelj najlakse prihvacene krivotvorine (samo oznaka iz baze)
        rep[db]["failure"]["forger"] = by_key[db][rep[db]["failure"]["forgery"]].get("forger")
    with open(os.path.join(RESULTS, "analiza.json"), "w") as fh:
        json.dump(rep, fh, indent=1, default=str)
    print(json.dumps({db: {k: rep[db][k] for k in ("per_fold", "per_user_dtw", "correlation", "failure")}
                      for db in DBS}, indent=1, default=str))


if __name__ == "__main__":
    main()
