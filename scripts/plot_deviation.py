"""Vizualizacija odstupanja: gdje testni potpis odstupa od referentnog (DTW poravnanje).

Za odabranu testnu osobu uzima predlozak (referentni potpis najblizi ostalima), jedan stvarni
testni potpis i jednu vjestu krivotvorinu. Oba testna potpisa poravna s predloskom DTW-om i
svaku tocku oboji prema lokalnoj udaljenosti od sparene tocke predloska (ista ljestvica boja).
Koriste se postavke (normalizacija, znacajke, pojas) koje je DTW odabrao za podjelu u kojoj
je ta osoba testna.

Pokretanje: python scripts/plot_deviation.py svc07 [kljuc_stvarnog] [kljuc_krivotvorine]
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import LineCollection  # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from src.common import RESULTS, load_db  # noqa: E402
from src.dtw import DTWVerifier, dtw_path  # noqa: E402
from scripts.run_dtw import features_for  # noqa: E402


def local_cost_per_point(path, local, n):
    cost = np.zeros(n)
    cnt = np.zeros(n)
    for (i, _), c in zip(path, local):
        cost[i] += c
        cnt[i] += 1
    return cost / np.maximum(cnt, 1)


def stroke_breaks(sig) -> np.ndarray:
    """True za svaki par susjednih tocaka izmedu kojih je olovka bila podignuta."""
    down = np.where(sig["raw"][:, 4] > 0)[0]
    if len(down) != len(sig["feat"]):
        return np.zeros(len(sig["feat"]) - 1, dtype=bool)
    return np.diff(down) > 1


def draw(ax, xy, cost, vmax, title, breaks):
    seg = np.stack([xy[:-1], xy[1:]], axis=1)[~breaks]
    lc = LineCollection(seg, cmap="viridis", norm=plt.Normalize(0, vmax), linewidth=2.2)
    lc.set_array(((cost[:-1] + cost[1:]) / 2)[~breaks])
    ax.add_collection(lc)
    ax.autoscale()
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title(title, fontsize=11)
    return lc


def main(user="svc07", gen_key=None, forg_key=None):
    db = "svc2004" if user.startswith("svc") else "mobisig"
    by_key, folds = load_db(db)
    cfg = json.load(open(os.path.join(RESULTS, "dtw_results.json")))[db]["per_fold"]
    fold = next(f for f in folds if user in f["test"])
    c = next(x for x in cfg if x["fold"] == fold["fold"])
    F = features_for(by_key, fold, c["normalization"], c["features"])
    prot = next(p for p in fold["test_protocol"] if p["user"] == user)
    ver = DTWVerifier(band=c["band"])
    model = ver.enroll([F[k] for k in prot["refs"]])
    tpl_key = prot["refs"][model["template"]]
    gen_key = gen_key or prot["genuine"][0]
    forg_key = forg_key or prot["skilled"][0]

    items = []
    for key, label in ((gen_key, "Stvarni potpis"), (forg_key, "Vješta krivotvorina")):
        path, local = dtw_path(F[key], F[tpl_key], band=c["band"])
        cost = local_cost_per_point(path, local, len(F[key]))
        items.append((key, label, cost, ver.score(model, F[key])))
    vmax = np.percentile(np.concatenate([it[2] for it in items]), 98)

    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
    tpl_xy = by_key[tpl_key]["feat"][:, :2].astype(float)
    cut = np.where(stroke_breaks(by_key[tpl_key]))[0] + 1
    tpl_xy = np.insert(tpl_xy, cut, np.nan, axis=0)
    axes[0].plot(tpl_xy[:, 0], tpl_xy[:, 1], color="0.3", lw=1.5)
    axes[0].set_aspect("equal"); axes[0].axis("off")
    axes[0].set_title(f"Referentni potpis – predložak ({tpl_key})", fontsize=11)
    for ax, (key, label, cost, sc) in zip(axes[1:], items):
        lc = draw(ax, by_key[key]["feat"][:, :2], cost, vmax, f"{label} ({key})\nrezultat DTW-a: {sc:.2f}",
                  stroke_breaks(by_key[key]))
    cb = fig.colorbar(lc, ax=axes[1:], fraction=0.03, pad=0.02)
    cb.set_label("lokalno odstupanje od predloška")
    out_dir = os.path.join(RESULTS, "figures")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f"odstupanje_{gen_key}_{forg_key}.png")
    fig.savefig(out, dpi=200, bbox_inches="tight")
    print(out, "prag podjele:", round(c["threshold"], 3))


if __name__ == "__main__":
    main(*sys.argv[1:])
